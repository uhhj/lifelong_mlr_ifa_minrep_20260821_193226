"""Check the dense-start reference and swap archived camera views at the matched start pose."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from replay import rounded, records


def check(project):
    tools = project / "agilex_data_tools"
    run = project / "offline_diagnostics/b3_drawer_state4_20261209"
    cache = run / "cache"
    station = tools / "piper_test_console_pika_b1_full_v1"
    sys.path.insert(0,str(station))
    from b3_drawer_policy import load, local_actions
    from i1_eef_ik import fk, solve
    from catalog import catalog
    profiles=catalog()
    models={g:load(profiles[f"B3-Drawer-{g}10-20261210"],torch.device("cuda"),tools)[0] for g in ("D","C")}
    meta=json.loads((cache/"metadata.json").read_bytes())
    spans=json.loads((cache/"startup.json").read_bytes())
    idx,ep=next((j,e) for j,e in enumerate(meta["episodes"]) if e["episode_id"]=="20261209_203552_2572636")
    assert ep["split"]=="train" and spans[idx]["status"]=="eligible"
    lo=ep["start"]
    arrays={k:np.load(cache/(k+".npy"),mmap_mode="r") for k in ("state","images","prefix","command","stamps_ns","gap_after")}
    prefix=np.concatenate([arrays["prefix"][idx],arrays["images"][lo:lo+1]])[None]
    def displacement(x,q,grp):
        raw=local_actions(models[grp],x,q[None],use_state=grp=="C")[0]
        joint=solve(q[:6].astype(float),raw[:,:6])
        return fk(joint[-1])[0]-fk(q[:6].astype(float))[0]
    demo=[]
    for n in range(0,65,8):
        j=lo+n
        assert not arrays["gap_after"][max(lo,j-7):j+7].any()
        img=prefix if n==0 else arrays["images"][j-7:j+1][None]
        q=arrays["state"][j]
        expert=fk(arrays["command"][j+7,:6].astype(float))[0]-fk(q[:6].astype(float))[0]
        demo.append({"offset_s":rounded((arrays["stamps_ns"][j]-arrays["stamps_ns"][lo])/1e9),
                     "expert_xyz":rounded(expert),**{g:rounded(displacement(img,q,g)) for g in models}})
    swaps={}
    for stamp in ("142853","143122"):
        folder,=(tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        d=folder.with_suffix("")
        first=next(r for r in records(d/"inputs.jsonl") if r["mode_at_query"]=="execute" and r["plan"]["recomputed"])
        q=np.array(first["q"],dtype=np.float32)
        x=np.stack([np.stack(np.split(cv2.cvtColor(cv2.imread(str(d/w["images"]["model"])),cv2.COLOR_BGR2RGB),2,axis=1)) for w in first["window"]]).transpose(0,1,4,2,3)[None].copy()
        trials={}
        for name,which in (("field",()),("demo_wrist",(1,)),("demo_overhead",(0,)),("demo_both",(0,1))):
            v=x.copy()
            for view in which:v[:,:,view]=prefix[:,:,view]
            trials[name]={g:rounded(displacement(v,q,g)) for g in models}
        swaps[stamp]=trials
    return {"reference":demo,"starting_view_swap":swaps}


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]))))
