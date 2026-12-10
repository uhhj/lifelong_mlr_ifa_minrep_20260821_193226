"""Episode-level B3 C10 offline closure and pull checks on three field logs and eight test demonstrations."""
import hashlib
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch

RUNS=("185124","185250","185443")
PROFILE="B3-Drawer-C10-20261210"
REFERENCE="20261209_203552_2572636"
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x) for x in p.read_bytes().splitlines() if x.strip()]
def r(x):return round(float(x),5)

def evaluate(project, alignment=0, field=True):
    work=project/"agilex_data_tools"
    sys.path.insert(0,str(work/"piper_test_console_pika_b1_full_v1"))
    from catalog import catalog
    from b3_drawer_policy import load,local_actions
    from i1_eef_ik import fk,compose
    from i1_native_can import bounded_i1_target
    from bus import TargetGuardFault
    torch.set_num_threads(2);cv2.setNumThreads(1)
    profile=catalog()[PROFILE]
    net=load(profile,torch.device("cuda"),work)[0]
    base=project/"offline_diagnostics/b3_drawer_state4_20261209"
    ca=base/"cache"
    state,imgs,ns,gaps,valid=[np.load(ca/(k+".npy"),mmap_mode="r") for k in ("state","images","stamps_ns","gap_after","gripper_valid")]
    eps=read(ca/"metadata.json")["episodes"]
    train,test=([e for e in eps if e["split"]==s] for s in ("train","test"))
    assert len(train)==50 and len(test)==8
    assert len({e["episode_id"] for e in eps})==len(eps)
    marks={e["episode"]:e["visual_phase_rows"] for e in read(base/"audit/episode_audit.json")}
    def bounds(e):
        off=e["start"]-e["source_rows_inclusive"][0]
        return tuple(off+marks[e["episode_id"]][k] for k in ("closing","release"))
    directions=[]
    for e in train:
        c,release=bounds(e)
        a,b=fk(state[[c,release],:6].astype(float))[0]
        dv=(b-a)[:2];directions.append(dv/np.linalg.norm(dv))
        if e["episode_id"]==REFERENCE:ref=a
    axis=np.median(directions,axis=0);axis/=np.linalg.norm(axis)
    def predict(view,q):
        st=np.array(q,dtype=np.float32)
        raw=local_actions(net,np.ascontiguousarray(view[None]),st[None],use_state=True)[0]
        xyz=compose(st[:6].astype(float),raw[:,:6])[0]
        end=(xyz[-1,:2]-fk(st[:6].astype(float))[0][:2])@axis
        return raw[:,6],xyz,float(end)
    def score(w,t,p,blocks,i0,by,initial,prior_ns,six,valid_fb,terminal=None):
        # Blocks store the original/replayed recomputation index and its eighth-step pull projection.
        w,t,p=np.asarray(w),np.asarray(t,dtype=np.int64),np.asarray(p)
        assert np.all(np.diff(t)>0) and np.isfinite(w).all() and np.isfinite(p).all()
        close=(p<50.)&(p<w)
        ids=np.arange(len(w))
        def idx(mask):
            vv=np.flatnonzero(mask)
            return int(vv[0]) if len(vv) else None
        def when(i):return None if i is None else r((t[i]-t[i0])*1e-9)
        req=idx(close & valid_fb & (ids>=i0) & (ids<=by))
        def pull(lower,limit,threshold=5.):
            if lower is None:return None
            for (a,x),(b,y) in zip(blocks,blocks[1:]):
                if lower<=a<b<limit and x>threshold and y>threshold:return b
            return None
        record=dict(reference_feedback_mm=r(w[i0]),any_close=bool(close.any()),pre_phase_close_frames=int(sum(close[:i0])),
                    timely_request=req is not None,request_s=when(req),unrestricted_pull=when(pull(i0,len(w))),
                    request_then_pull=when(pull(req,len(w))),feedback_min_post_mm=r(min(w[i0:])),phase_frames=int(by-i0+1),
                    post_blocks=sum(i>=i0 for i,_ in blocks),max_post_endpoint_mm=r(max([v for i,v in blocks if i>=i0],default=-999.)),
                    modes={})
        for label in ("binary_15_50","continuous_open"):
            last=float(initial);last_t=int(prior_ns);sent=[];stop=None
            for i,(pw,fb,tn) in enumerate(zip(p,w,t)):
                desired=15. if close[i] else (50. if label=="binary_15_50" else float(pw))
                try:
                    last=bounded_i1_target(six+[desired],six+[float(fb)],six+[last],(int(tn)-last_t)*1e-9,b3_tracking=True)[6]
                except TargetGuardFault as err:
                    v,=err.violations
                    assert v["axis"]=="夹爪" and v["tracking_exceeded"]
                    stop=dict(index=i,relative_s=when(i),previous_mm=r(last),feedback_mm=r(fb))
                    break
                sent.append(last);last_t=int(tn)
            if stop is None and terminal is not None:
                extra_pred,extra_feedback,extra_t=terminal
                extra_close=extra_pred<50. and extra_pred<extra_feedback
                desired=15. if extra_close else (50. if label=="binary_15_50" else extra_pred)
                try:
                    bounded_i1_target(six+[desired],six+[extra_feedback],six+[last],(extra_t-last_t)*1e-9,b3_tracking=True)
                except TargetGuardFault as err:
                    v,=err.violations
                    assert v["axis"]=="夹爪" and v["tracking_exceeded"]
                    stop=dict(index=len(w),relative_s=r((extra_t-int(t[i0]))*1e-9),previous_mm=r(last),feedback_mm=r(extra_feedback))
            sent=np.array(sent)
            n=len(sent)
            si=ids[:n]
            def in_phase(mask):
                return idx(mask & valid_fb[:n] & (si>=i0))
            at19=in_phase((sent<=19.) & close[:n])
            at15=in_phase((abs(sent-15.)<.001) & close[:n])
            pull_at=pull(i0,n)
            success=pull(at19,n)
            hold_pull=None
            if at19 is not None:
                for (a,x),(b,y) in zip(blocks,blocks[1:]):
                    if at19<=a<b<n and x>5. and y>5. and np.all(sent[a:b+1]<=19.):
                        hold_pull=b;break
            at_by=r(sent[by]) if by<n else None
            record["modes"][label]=dict(n_sent=n,stop=stop,min_sent_mm=r(min(sent)) if n else None,
                sent_close_any=bool(np.any(close[:n])),sent_close_in_phase=req is not None and req<n,
                close19=when(at19),close15=when(at15),pull=when(pull_at),joint=when(success),
                held_through_pull=when(hold_pull),sent_at_phase_end_mm=at_by,
                close19_by_phase_end=at19 is not None and at19<=by)
        return record
    out={"initial_chunk_steps":8-alignment,"weights_sha256":profile["sha256"],"axis_xy":axis.round(6).tolist(),"test":{},"field":{}}
    for e in test:
        c,release=bounds(e);lo=e["start"]
        # A fresh eight-frame history follows any pre-grasp camera gap.
        pre=np.flatnonzero(gaps[lo:c])
        if len(pre):lo=lo+int(pre[-1])+1
        first=lo+7
        assert first<c<release<e["stop"] and not gaps[lo:release-1].any()
        assert np.all(np.diff(ns[lo:release])>0)
        pred=[];blocks=[]
        assert 0<=alignment<8
        starts=[first,*range(first+8-alignment,release,8)]
        for j,next_j in zip(starts,[*starts[1:],release]):
            jaw,_,end=predict(imgs[j-7:j+1],state[j])
            blocks.append((j-first,end))
            pred.extend(jaw[:next_j-j])
        tip=fk(state[c:release,:6].astype(float))[0]
        outward=(tip[:,:2]-tip[0,:2])@axis
        reached=np.flatnonzero(outward>=10.)
        assert len(reached)
        by=c+int(reached[0])
        v=score(state[first:release,6],ns[first:release],pred,blocks,c-first,by-first,
                state[first,6],ns[first-1],state[first,:6].tolist(),valid[first:release].astype(bool))
        v.update(reference="visual_closing",actual_pull10_s=r((ns[by]-ns[c])*1e-9),
                 actual_pull10_feedback_mm=r(state[by,6]),clean_phase=bool(valid[c:by+1].all()),
                 source_frames=release-first,pre_grasp_gaps=int(len(pre)))
        out["test"][str(e["reverse_rank"])]=v
    if not field:return out
    for key in RUNS:
        path,=(work/"policy_runs").glob(f"20261210_{key}_*{PROFILE}.jsonl")
        ev=rows(path);start=next(x for x in ev if x["event"]=="start")
        sent=[x for x in ev if x.get("sent") and x.get("mode")=="execute"]
        assert ev[0]["policy"]["sha256"]==profile["sha256"]
        nq={x["stamp"]:x for x in rows(path.with_suffix("")/"inputs.jsonl") if x.get("mode_at_query")=="execute"}
        xyz=fk(np.array([x["measured_at_send"][:6] for x in sent],float))[0]
        hist=fk(np.array([x["p"][:6] for x in sent],float))[0]
        near=int(np.argmin(np.linalg.norm(xyz-ref,axis=1)))
        blocks=[];last=None;err_xyz=err_w=0.
        for i,x in enumerate(sent):
            plan=nq[x["stamp"]]["plan"];g=plan["chunk_stamp"]
            if g!=last:
                aq=nq[g];win=aq["window"]
                assert len(win)==8 and all(0<b["stamp"]-a["stamp"]<=50_000_000 and all(b["cameras"][v]["sequence"]-a["cameras"][v]["sequence"]==1 for v in ("wrist","external")) for a,b in zip(win,win[1:]))
                frames=[]
                for w in win:
                    im=cv2.cvtColor(cv2.imread(str(path.with_suffix("")/w["images"]["model"])),cv2.COLOR_BGR2RGB)
                    frames.append(np.stack(np.split(im,2,axis=1)).transpose(0,3,1,2))
                jaw,tip,end=predict(np.stack(frames),aq["q"])
                blocks.append((i,end));last=g
            offset=plan["offset"]
            err_xyz=max(err_xyz,float(np.linalg.norm(tip[offset]-hist[i])))
            err_w=max(err_w,abs(jaw[offset]-x["p"][6]))
        assert err_xyz<.001 and err_w<.001
        fault=next(x for x in ev if x["event"]=="target_guard_fault")
        terminal=(fault["prediction"][6],fault["measured_at_send"][6],fault["mono_ns"])
        v=score([x["measured_at_send"][6] for x in sent],[x["mono_ns"] for x in sent],[x["p"][6] for x in sent],
                blocks,near,len(sent)-1,start["initial"][6],start["mono_ns"],start["initial"][:6],[True]*len(sent),terminal)
        v.update(reference="nearest_demo_closing_pose_to_end",source_frames=len(sent),n_blocks=len(blocks),pose_error_mm=r(err_xyz),
                 jaw_error_mm=r(err_w),record_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        out["field"][key]=v
    return out

if __name__=="__main__":
    alignment=int(sys.argv[2]) if len(sys.argv)>2 else 0
    print(json.dumps(evaluate(Path(sys.argv[1]),alignment,alignment==0)))
