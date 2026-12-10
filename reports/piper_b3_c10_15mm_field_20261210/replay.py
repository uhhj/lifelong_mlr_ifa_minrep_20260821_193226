"""Replay executed blocks, then isolate vision and state changes on the block closest to the reference grasp."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

SESSIONS=("161851","162003","162238")
REFERENCE="20261209_203552_2572636"
KEY="B3-Drawer-C10-20261210"


def rows(p):
    return [json.loads(b) for b in p.read_bytes().splitlines() if b.strip()]


def analyze(project):
    tools=project/"agilex_data_tools"
    sys.path.insert(0,str(tools/"piper_test_console_pika_b1_full_v1"))
    from b3_drawer_policy import load,local_actions
    from i1_eef_ik import fk,compose
    from catalog import catalog
    root=project/"offline_diagnostics/b3_drawer_state4_20261209"
    cache=root/"cache"
    ep=next(e for e in json.loads((cache/"metadata.json").read_bytes())["episodes"] if e["episode_id"]==REFERENCE)
    row=next(a["visual_phase_rows"]["closing"] for a in json.loads((root/"audit/episode_audit.json").read_bytes()) if a["episode"]==REFERENCE)
    k=ep["start"]+row-ep["source_rows_inclusive"][0]
    imgs=np.load(cache/"images.npy",mmap_mode="r")
    states=np.load(cache/"state.npy",mmap_mode="r")
    ref=fk(states[k,:6].astype(float))[0]
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    profile=catalog()[KEY]
    model=load(profile,torch.device("cuda"),tools)[0]
    out={}
    for stamp in SESSIONS:
        p,=(tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        records=rows(p)
        assert records[0]["policy"]["sha256"]==profile["sha256"]
        live=[e for e in records if e.get("mode")=="execute" and e.get("sent")]
        obs={e["stamp"]: e for e in rows(p.with_suffix("")/"inputs.jsonl") if e.get("mode_at_query")=="execute"}
        measured=fk(np.array([e["measured_at_send"][:6] for e in live]))[0]
        near=int(np.argmin(np.linalg.norm(measured-ref,axis=1)))
        by_block={}
        for i,e in enumerate(live):
            trace=obs[e["stamp"]]["plan"]
            by_block.setdefault(trace["chunk_stamp"],[]).append((i,trace["offset"],e))
        pos_err=[]
        jaw_err=[]
        swap={}
        for anchor,members in by_block.items():
            query=obs[anchor]
            state=np.asarray(query["q"],dtype=np.float32)
            frames=[]
            for f in query["window"]:
                img=cv2.cvtColor(cv2.imread(str(p.with_suffix("")/f["images"]["model"])),cv2.COLOR_BGR2RGB)
                frames.append(np.stack(np.split(img,2,axis=1)))
            x=np.stack(frames).transpose(0,1,4,2,3).copy()
            inp=local_actions(model,x[None],state[None],use_state=True)[0]
            xyz=compose(state[:6].astype(float),inp[:,:6])[0]
            for i,offset,e in members:
                pos_err.append(float(np.linalg.norm(xyz[offset]-fk(np.array(e["p"][:6]))[0])))
                jaw_err.append(float(abs(inp[offset,6]-e["p"][6])))
                if i!=near:
                    continue
                demo=imgs[k-offset-7:k-offset+1]
                demostate=states[k-offset].copy()
                assert demo.shape==x.shape
                for name,ov,wr,num in (("original",False,False,"original"),("demo_wrist",False,True,"original"),
                              ("demo_overhead",True,False,"original"),("demo_jaw",False,False,"width"),
                              ("demo_joints",False,False,"six"),("demo_state",False,False,"all")):
                    hist=x.copy()
                    if ov:hist[:,0]=demo[:,0]
                    if wr:hist[:,1]=demo[:,1]
                    q=state.copy()
                    if num in ("six","all"):q[:6]=demostate[:6]
                    if num in ("width","all"):q[6]=demostate[6]
                    y=local_actions(model,hist[None],q[None],use_state=True)[0,offset]
                    # Keep the physical FK anchor fixed to isolate changes in the network input.
                    target=compose(state[:6].astype(float),y[:6])[0]
                    swap[name]=dict(width_mm=round(float(y[6]),3),goal_error_to_grasp_mm=round(float(np.linalg.norm(target-ref)),3),
                              xyz_minus_ref_mm=(target-ref).round(3).tolist())
        assert max(pos_err)<.001 and max(jaw_err)<.001
        out[stamp]=dict(n=len(live),blocks=len(by_block),max_replay_tip_error_mm=round(max(pos_err),8),
                        max_replay_width_error_mm=round(max(jaw_err),8),swap_at_nearest=swap)
    return out

if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1])),ensure_ascii=False))
