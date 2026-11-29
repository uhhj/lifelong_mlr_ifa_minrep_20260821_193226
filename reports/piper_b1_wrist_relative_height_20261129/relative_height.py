"""Calibrate relative jaw height from visible wood edges, with an episode-disjoint replay."""
from collections import Counter
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PRIVATE=Path(sys.argv[8])
HEIGHT=Path(sys.argv[9])
WRIST=Path(sys.argv[10])
sys.path[:0]=[str(PRIVATE),str(WRIST)]
from train import archived_inputs, labels, read, sha
from replay_wrist import pure_functions
from wrist_memory import WristMemory


def write(name,data):
    dst=HERE/name
    work=dst.with_suffix(".partial")
    work.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    work.replace(dst)


def feature(box,rotation):
    x,y,w,_=map(float,box)
    up=rotation[2]
    image=np.array([(x+w/2-355)*35/w,(y-360)*35/w,35*(145/w-1)])
    return np.r_[image,up*15.,np.outer(up,image).ravel()]


def robust_fit(x,y):
    center=np.mean(x,axis=0)
    spread=np.maximum(np.std(x,axis=0),1.)
    design=np.c_[np.ones(len(x)),(x-center)/spread]
    weights=np.ones(len(x))
    pen=np.diag([0.]+[3.]*(design.shape[1]-1))
    for _ in range(7):
        v=np.linalg.solve(design.T@(design*weights[:,None])+pen,design.T@(y*weights))
        d=abs(design@v-y)
        weights=np.minimum(1.,4./np.maximum(d,1e-9))
    return center,spread,v


def prediction(coef,x):
    center,spread,v=map(np.asarray,coef)
    return (x-center)/spread@v[1:]+v[0]


def get_context():
    ip=archived_inputs()
    _,m,_=ip.init()
    check=read(WRIST/"outcomes.json")
    assert check["calibration_sha"]==sha(HEIGHT/"calibration.json")
    assert sha(HEIGHT/"outcomes.json")==check["prior_height_sha"]
    assert sha(PRIVATE/"gripper_head.pt")==check["identity"]["head"]
    assert all(sha(ip.live/f)==v for f,v in check["identity"]["guard"].items())
    return ip,m,check


def tool_arrays(rec,ip,m):
    seq=rec["rows"]
    okay=np.array([ip.rp.valid(x) for x in seq])
    q=np.array([ip.rp.at(x,"feedback") if v else [0.]*7 for x,v in zip(seq,okay)])
    cmd=np.array([ip.rp.at(x,"target")[6] if v else np.nan for x,v in zip(seq,okay)],dtype=np.float32)
    stamp=np.array([x["sample_monotonic_ns"] for x in seq],dtype=np.int64)
    transforms=m.aligner.flange(np.rad2deg(q[:,:6]))
    rotation=transforms[:,:3,:3]
    tip=transforms[:,:3,3]+rotation@m.aligner.par["tip"]
    return okay,q,cmd,stamp,rotation,tip


def gather(ip,m,rec,expert_close,view_functions):
    from b1_alignment_gate import wrist_block,wrist_centered
    valid,q,cmd,stamp,rotation,tip=tool_arrays(rec,ip,m)
    if expert_close is None:
        _,mark=labels(cmd,stamp)
        expert_close=mark["close"]
    if expert_close is None:
        return []
    c=expert_close
    closed=valid & (q[:,6]<=49)
    contacts=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(closed,3).all(axis=1))
    contacts=contacts[(contacts>=c)&(contacts<=c+45)]
    if not len(contacts):
        return []
    contact=int(contacts[0])
    ref=tip[contact]
    close_dist=np.linalg.norm(tip[:,:2]-ref[:2],axis=1)
    up=tip[:,2]-ref[2]
    available=np.flatnonzero((np.arange(len(q))>=max(0,c-65)) & (np.arange(len(q))<contact) &
        valid & (q[:,6]>49) & (close_dist<=40.) & (up>=-15.) & (up<=65.))
    if not len(available):
        return []
    frames=WristMemory(*view_functions,wrist_centered)
    obs=[]
    wanted=set(available)
    for i in range(max(0,int(available[0])-5),int(available[-1])+1):
        if not valid[i]:
            continue
        image=ip.rp.imaging(rec,i,"wrist")
        box=wrist_block(image)
        _,source,face,support=frames.update(int(stamp[i]),image,float(q[i,6]),box,True)
        if i not in wanted:
            continue
        observed=support if support is not None else face
        if observed is None:
            continue
        obs.append(dict(frame=int(i),offset=int(i-c),ref_z_mm=float(up[i]),
            features=feature(observed,rotation[i]).tolist(),
            used_current_support=bool(support is not None)))
    return obs


def fit_view(episode_features):
    x=np.array([r["features"] for rows in episode_features.values() for r in rows])
    y=np.array([r["ref_z_mm"] for rows in episode_features.values() for r in rows])
    d=np.array([r["offset"] for rows in episode_features.values() for r in rows])
    ids=np.array([e for e,rows in episode_features.items() for _ in rows])
    support=np.array([r["used_current_support"] for rows in episode_features.values() for r in rows])
    assert len(set(ids))>=25 and len(x)>300
    held=np.empty(len(x))
    for e in set(ids):
        mask=ids==e
        held[mask]=prediction(robust_fit(x[~mask],y[~mask]),x[mask])
    close=(-2<=d)&(d<=0)
    anchors=[]
    for e in set(ids[close]):
        # One value per episode. Partial visibility reduces available samples.
        anchors.append(float(np.max(held[close & (ids==e)])))
    assert anchors
    cutoff=float(np.percentile(anchors,95))
    lower,upper=np.percentile(x,[.5,99.5],axis=0)
    pad=np.maximum(.15*(upper-lower),2.)
    residual=abs(held-y)
    account=dict(
        episodes=len(set(ids)),observations=len(x),with_current_support=int(support.sum()),
        close_episodes=len(anchors),close_prediction_upper_mm=cutoff,
        leave_one_demo_out_mae_med_mm=float(np.median(residual)),
        leave_one_demo_out_abs_p90_mm=float(np.percentile(residual,90)),
        close_ground_truth_mm_p50_p95=np.percentile(y[close],[50,95]).tolist(),
        close_pred_within_upper_episodes=sum(z<=cutoff for z in anchors))
    return dict(coef=[v.tolist() for v in robust_fit(x,y)],lo=(lower-pad).tolist(),
        hi=(upper+pad).tolist(),limit=cutoff),account


@torch.inference_mode()
def fit():
    ip,m,prior=get_context()
    cv2.setNumThreads(1)
    from basis import rows
    from b1_alignment_gate import wrist_centered
    temporal=Path(sys.argv[4])/"temporal.py"
    lines=Path(sys.argv[5])/"wrist_lines.py"
    assert sha(temporal)==prior["edge_inputs"]["temporal"]
    assert sha(lines)==prior["edge_inputs"]["wrist_lines"]
    v=pure_functions(temporal,("edge_data","supported_box"))
    v.append(pure_functions(lines,("segments","face_candidates","outline_candidates","visible_face"))[-1])
    manifest=read(ip.root/"selection.json")
    lookup=read(PRIVATE/"training.json")["labels"]
    old=list(rows("train"))
    new=[]
    for entry in manifest["ranking"]:
        e=entry["id"]
        if e in lookup and lookup[e]["close"] is not None:
            f=ip.work/"batches/B1_20261123"/entry["source"]
            assert sha(f/"alignment.jsonl")==entry["alignment_sha256"]
            r=ip.rp.load_record(f,entry["first"])
            new.append((e,r))
    calibration={}
    counts={}
    for g,recs in (("archive",old),("regression",new)):
        assert not set(e for e,_ in recs).intersection(prior["cases"][g])
        file=HERE/f"fit_rows_{g}_private.json"
        if file.is_file():
            out=read(file)
            assert set(out)=={e for e,_ in recs}
        else:
            out={}
            for j,(e,r) in enumerate(recs,1):
                close=None if g=="archive" else lookup[e]["close"]
                out[e]=gather(ip,m,r,close,v)
                if j%10==0:
                    print("FIT",g,j,sample_count(out),flush=True)
            write(file.name,out)
        calibration[g],counts[g]=fit_view(out)
        print(g,counts[g],flush=True)
    write("relative_model_private.json",calibration)
    write("fit_receipt.json",dict(
        counts=counts,head=prior["identity"]["head"],arm=prior["identity"]["arm"],
        relative_model_sha=sha(HERE/"relative_model_private.json"),wrist_outcome_sha=sha(WRIST/"outcomes.json")))


def sample_count(group):
    return sum(len(r) for r in group.values())


def first(placement,rows,pose,band,new):
    p=placement()
    for r in rows:
        raw=r["wrist"] or (r["supplement"] and (not new or r["relative_ok"]))
        okay=bool(r["new_over"] and band[0]<=r["z_mm"]<=band[1] and raw)
        i=r["frame"]
        if p.next_goal(r["stamp"],r["intent"],pose[i],r["width"],vision=dict(stamp=r["stamp"],aligned=okay))==35:
            return i
    return None


def classify(frame,t):
    if frame is None:return "absent"
    return "early" if frame<t-8 else "late" if frame>t+8 else "within8"


@torch.inference_mode()
def replay():
    ip,m,prev=get_context()
    from b1_placement import B1Placement
    frozen=read(HEIGHT/"calibration.json")
    rows=read(WRIST/"frame_private.json")
    fit=read(HERE/"relative_model_private.json")
    receipt=read(HERE/"fit_receipt.json")
    assert sha(HERE/"relative_model_private.json")==receipt["relative_model_sha"]
    assert sha(WRIST/"outcomes.json")==receipt["wrist_outcome_sha"]
    proof={}
    groups={}
    for g in ("archive","regression"):
        f=frozen["fit_counts"][g]
        band=(f["min_mm"],f["max_mm"])
        model=fit[g]
        lo,hi=np.array(model["lo"]),np.array(model["hi"])
        proof[g]={}
        results={}
        for e,rec in ip.subjects(g):
            delta=ip.recorded(rec,m)
            known,stamps,_,_,pose,_,contact,_=delta
            _,_,_,_,R,xyz=tool_arrays(rec,ip,m)
            assert np.max(abs(xyz[known]-pose[known]))<1e-6
            data=rows[g][e]
            stamp_case=[]
            for r in data:
                i=r["frame"]
                assert r["stamp"]==stamps[i] and known[i]
                value=None
                why=None
                valid=False
                if r["supplement"]:
                    x=feature(r["support"],R[i])
                    value=float(prediction(model["coef"],x))
                    if np.any(x<lo) or np.any(x>hi):
                        why="outside_calibration"
                    elif value>model["limit"]:
                        why="too_high"
                    else:
                        valid=True
                stamp_case.append(dict(**r,relative_mm=value,relative_ok=valid,relative_reason=why,
                    expert_relative_mm=float(xyz[i,2]-xyz[contact,2])))
            proof[g][e]=stamp_case
            t=prev["cases"][g][e]["anchor"]
            old=first(B1Placement,stamp_case,pose,band,False)
            assert old==prev["cases"][g][e]["new_frame"]
            new=first(B1Placement,stamp_case,pose,band,True)
            assert new is None or (old is not None and new>=old)
            def at(i):
                if i is None:return None
                r=next(r for r in stamp_case if r["frame"]==i)
                return dict(frame=i,offset=i-t,visual_relative_mm=r["relative_mm"],
                            expert_relative_mm=r["expert_relative_mm"],reason=r["relative_reason"],near=r["near"])
            results[e]=dict(anchor=t,old=at(old),new=at(new),old_class=classify(old,t),new_class=classify(new,t),
                blocked_frames=dict(Counter(r["relative_reason"] for r in stamp_case if r["relative_reason"])))
        groups[g]=results
    assert [len(groups[k]) for k in ("archive","regression")]==[20,32]
    assert all(sha(ip.live/f)==v for f,v in prev["identity"]["guard"].items())
    result=dict(groups=groups,fit_receipt_sha=sha(HERE/"fit_receipt.json"),
        changes={g:dict(Counter(r["old_class"]+"->"+r["new_class"] for r in a.values())) for g,a in groups.items()},
        identity=prev["identity"],calibration_sha=prev["calibration_sha"])
    write("outcomes.json",result)
    write("frames_private.json",proof)
    print("RELATIVE_HEIGHT_DONE",result["changes"],flush=True)


if __name__=="__main__":
    if sys.argv[-1]=="fit":
        fit()
    else:
        assert sys.argv[-1]=="replay"
        replay()
