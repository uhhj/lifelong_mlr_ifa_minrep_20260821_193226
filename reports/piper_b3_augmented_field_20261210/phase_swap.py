"""Pair the logged block closest to the reference close pose with the demonstration's annotated close frame."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def audit(project):
    tools=project/"agilex_data_tools"
    sys.path.insert(0,str(tools/"piper_test_console_pika_b1_full_v1"))
    from catalog import catalog
    from b3_drawer_policy import load,local_actions
    from i1_eef_ik import fk
    train=project/"offline_diagnostics/b3_drawer_state4_20261209"
    cache=train/"cache"
    ep=next(x for x in json.loads((cache/"metadata.json").read_bytes())["episodes"] if x["episode_id"]=="20261209_203552_2572636")
    row=next(r["visual_phase_rows"]["closing"] for r in json.loads((train/"audit/episode_audit.json").read_bytes()) if r["episode"]==ep["episode_id"])
    k=ep["start"]+row-ep["source_rows_inclusive"][0]
    images=np.load(cache/"images.npy",mmap_mode="r")
    states=np.load(cache/"state.npy",mmap_mode="r")
    refpos=fk(states[k,:6].astype(float))[0]
    model=load(catalog()["B3-Drawer-Noise05-20261210"],torch.device("cuda"),tools)[0]
    output={}
    for stamp in ("153204","153323"):
        path,=(tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        events=rows(path)
        sent=[e for e in events if e.get("sent") and e.get("mode")=="execute"]
        queries={q["stamp"]:q for q in rows(path.with_suffix("")/"inputs.jsonl") if q["mode_at_query"]=="execute"}
        xyz=fk(np.array([e["measured_at_send"][:6] for e in sent]))[0]
        near=int(np.argmin(np.linalg.norm(xyz-refpos,axis=1)))
        event=sent[near]
        plan=queries[event["stamp"]]["plan"]
        q=queries[plan["chunk_stamp"]]
        offset=plan["offset"]
        hist=[]
        for f in q["window"]:
            rgb=cv2.cvtColor(cv2.imread(str(path.with_suffix("")/f["images"]["model"])),cv2.COLOR_BGR2RGB)
            hist.append(np.stack(np.split(rgb,2,axis=1)))
        x=np.stack(hist).transpose(0,1,4,2,3)
        aligned=k-offset
        d=images[aligned-7:aligned+1]
        assert d.shape==x.shape
        out={}
        for ov,wr,st in [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,1,1)]:
            pair=x.copy()
            if ov:pair[:,0]=d[:,0]
            if wr:pair[:,1]=d[:,1]
            state=states[aligned] if st else q["q"]
            y=local_actions(model,pair[None],np.array([state],dtype=np.float32),use_state=True)[0,offset,6]
            out[f"overhead{ov}_wrist{wr}_state{st}"]=round(float(y),3)
        assert abs(out["overhead0_wrist0_state0"]-event["p"][-1])<.001
        output[stamp]=dict(source="1 = demonstration, 0 = original executed observation",offset=offset,matched_demo_close_row=row,output_mm=out)
    return output

if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]))))
