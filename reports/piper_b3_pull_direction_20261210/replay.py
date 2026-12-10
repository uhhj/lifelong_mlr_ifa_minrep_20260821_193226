"""Compare relative arm targets before inverse kinematics, the targets dispatched and successful input histories."""
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REF="20261209_203552_2572636"

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]

def rounded(x):
    return np.asarray(x,dtype=float).round(4).tolist()

def analyze(project):
    tools=project/"agilex_data_tools"
    sys.path.insert(0,str(tools/"piper_test_console_pika_b1_full_v1"))
    from b3_drawer_policy import local_actions,load
    from i1_eef_ik import fk,compose
    from catalog import catalog
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    root=project/"offline_diagnostics/b3_drawer_state4_20261209"
    cache=root/"cache"
    ar={k:np.load(cache/(k+".npy"),mmap_mode="r") for k in ("state","command","images","stamps_ns","gap_after")}
    eps=read(cache/"metadata.json")["episodes"]
    phases={e["episode"]:e["visual_phase_rows"] for e in read(root/"audit/episode_audit.json")}
    def marks(ep):
        a=ep["start"]-ep["source_rows_inclusive"][0]
        return tuple(a+phases[ep["episode_id"]][k] for k in ("closing","release"))
    def unit(a):
        return a/np.linalg.norm(a)
    directions=[]
    for ep in eps:
        if ep["split"]=="train":
            c,r=marks(ep)
            pos=fk(ar["state"][[c,r],:6].astype(float))[0]
            directions.append(unit((pos[1]-pos[0])[:2]))
    axis=unit(np.median(directions,axis=0))
    def outward(v):
        return v[...,:2] @ axis
    def infer(x,q,model):
        y=local_actions(model,x[None].copy(),np.array([q],dtype=np.float32),use_state=True)[0]
        pos=compose(q[:6].astype(float),y[:,:6])[0]
        return pos,y[:,6]
    def describe(v):
        return dict(n=len(v),positive=int(np.sum(np.asarray(v)>0)),p10_p50_p90=rounded(np.percentile(v,[10,50,90])))
    result={}
    ref=next(ep for ep in eps if ep["episode_id"]==REF)
    rc,rr=marks(ref)
    rd=(ar["stamps_ns"][rc:rr+1]-ar["stamps_ns"][rc])*1e-9
    for stamp,kind in [("153204","Noise05"),("151807","C10")]:
        key=f"B3-Drawer-{kind}-20261210"
        model=load(catalog()[key],torch.device("cuda"),tools)[0]
        log,=(tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        events=rows(log)
        t0=next(r["mono_ns"] for r in events if r["event"]=="start")
        records=[r for r in events if r.get("mode")=="execute" and r.get("sent")]
        first=next(i for i,r in enumerate(records) if r["pika_target_mm"]==30)
        use=records[first:]
        observations={r["stamp"]:r for r in rows(log.with_suffix("")/"inputs.jsonl") if r["mode_at_query"]=="execute"}
        plans={}
        for e in use:
            plan=observations[e["stamp"]]["plan"]
            plans.setdefault(plan["chunk_stamp"],[]).append((plan["offset"],e))
        errs=[]; clamp=[]; lead=[]; sent_lead=[]; summaries=[]; swaps=[]
        for stamp_block,members in plans.items():
            q=observations[stamp_block]
            anchor=np.array(q["q"],dtype=np.float32)
            frames=[]
            for w in q["window"]:
                rgb=cv2.cvtColor(cv2.imread(str(log.with_suffix("")/w["images"]["model"])),cv2.COLOR_BGR2RGB)
                frames.append(np.stack(np.split(rgb,2,axis=1)))
            field=np.stack(frames).transpose(0,1,4,2,3)
            world,jaw=infer(field,anchor,model)
            zero=fk(anchor[:6].astype(float))[0]
            values=outward(world-zero)
            for offset,e in members:
                actual_at_image=fk(np.array(e["q"][:6]))[0]
                pred,sent=fk(np.array([e["p"][:6],e["sent"][:6]]))[0]
                errs.append(np.linalg.norm(world[offset]-pred))
                clamp.append(np.linalg.norm(pred-sent))
                lead.append(outward(world[offset]-actual_at_image))
                sent_lead.append(outward(sent-actual_at_image))
            first_off,first_event=members[0]
            block_s=(stamp_block-use[0]["stamp"])*1e-9
            summaries.append(dict(t_rel_close_s=rounded(block_s),used_offsets=[o for o,_ in members],endpoint_from_anchor=rounded(values[-1]),
                                  within_chunk_shift=rounded(values[-1]-values[0]),minmax=rounded([min(values),max(values)]),
                                  unused_tail_outward_vs_anchor=bool(np.any(values[max(o for o,_ in members)+1:]>0))))
            if .0<=block_s<=rd[-1] and len(set(q["window"][i]["stamp"] for i in range(8)))==8:
                h=rc+int(np.argmin(abs(rd-block_s)))
                demo=ar["images"][h-7:h+1]
                dstate=ar["state"][h].copy()
                arms={}
                for name,pair,state in (("field",field,anchor),("demo_wrist",np.stack([field[:,0],demo[:,1]],axis=1),anchor),
                        ("demo_feedback",field,dstate),("demo_jaw_only",field,np.r_[anchor[:6],dstate[6]].astype(np.float32)),
                        ("demo_all",demo,dstate)):
                    pos,_=infer(pair,state,model)
                    arms[name]=rounded(outward(pos[-1]-fk(state[:6].astype(float))[0]))
                swaps.append(dict(t_rel_close=rounded(block_s),horizon_endpoint=arms))
        assert max(errs)<.001
        test_rows=[]
        for ep in [ref]+[e for e in eps if e["split"]=="test"]:
            c,r=marks(ep)
            series=[]
            for k in range(c,r-7,4):
                if np.any(ar["gap_after"][k-7:k+7]):continue
                state=ar["state"][k].copy()
                xyz=fk(state[:6].astype(float))[0]
                expert=fk(ar["command"][k:k+8,:6].astype(float))[0]
                future=fk(ar["state"][k+7,:6].astype(float))[0]
                pos,_=infer(ar["images"][k-7:k+1],state,model)
                series.append(((ar["stamps_ns"][k]-ar["stamps_ns"][c])*1e-9,outward(pos[-1]-xyz),outward(expert[-1]-xyz),outward(future-xyz),outward(pos[-1]-pos[0])))
            test_rows.append(dict(split=ep["split"],training_ref=ep["episode_id"]==REF,rank=ep["reverse_rank"],series=np.array(series).round(4).tolist()))
        result[stamp]=dict(key=key,first_close_t_s=rounded((use[0]["mono_ns"]-t0)*1e-9),observations_after_close=len(use),
                   decode_error_vs_log_mm=rounded(max(errs)),max_sent_minus_pred_after_close_mm=rounded(max(clamp)),
                   selected_targets_from_image_mm=describe(lead),sent_from_image_mm=describe(sent_lead),blocks=summaries,
                   swaps=swaps,reference_and_test=test_rows,inputs_digest=hashlib.sha256((log.with_suffix("")/"inputs.jsonl").read_bytes()).hexdigest())
        del model
    return result

if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1]))))
