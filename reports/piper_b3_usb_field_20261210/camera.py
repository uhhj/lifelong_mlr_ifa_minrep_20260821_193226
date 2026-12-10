"""Swap real camera histories between closed-intent and open-intent field runs at startup."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
from audit import rows, rounded


def inspect(project):
    tools=project/"agilex_data_tools"
    sys.path.insert(0,str(tools/"piper_test_console_pika_b1_full_v1"))
    from catalog import catalog
    from b3_drawer_policy import load, local_actions
    model=load(catalog()["B3-Drawer-C10-20261210"],torch.device("cuda"),tools)[0]
    views={}
    for key in ("145609","145756","150037","150120","150224"):
        path,=(tools/"policy_runs").glob(f"20261210_{key}_*B3*.jsonl")
        d=path.with_suffix("")
        first=next(r for r in rows(d/"inputs.jsonl") if r["mode_at_query"]=="execute")
        seq=[]
        for w in first["window"]:
            rgb=cv2.cvtColor(cv2.imread(str(d/w["images"]["model"])),cv2.COLOR_BGR2RGB)
            seq.append(np.stack(np.split(rgb,2,axis=1)))
        x=np.stack(seq).transpose(0,1,4,2,3)[None].copy()
        views[key]=(x,np.array(first["q"],dtype=np.float32),first["p"][-1])
    def width(x,q):
        return float(local_actions(model,x,q[None],use_state=True)[0,0,6])
    pairs=[]
    for key,(x,q,current) in views.items():
        assert abs(width(x,q)-current)<0.001
        for donor,(src,donor_q,other) in views.items():
            if (current<50)==(other<50):continue
            out={}
            for name,indices in (("wrist",[1]),("overhead",[0]),("both",[0,1])):
                mix=x.copy()
                for idx in indices:mix[:,:,idx]=src[:,:,idx]
                out[name]=rounded(width(mix,q))
            # Fixed rectangles in 192x144 wrist images cover the moving inside edges of both fingers.
            finger=np.zeros((144,192),dtype=bool)
            finger[108:,73:100]=True
            finger[108:,114:141]=True
            for name,mask in (("finger_edges",finger),("rest_of_wrist",~finger)):
                mix=x.copy()
                mix[:,:,1]=np.where(mask[None,None,None],src[:,:,1],x[:,:,1])
                out[name]=rounded(width(mix,q))
            alt=q.copy();alt[-1]=donor_q[-1]
            out["jaw_only"]=rounded(width(x,alt))
            pairs.append(dict(recipient=key,donor=donor,orig=rounded(current),donor_orig=rounded(other),changed=out))
    counts={k:sum((p["orig"]<50)!=(p["changed"][k]<50) for p in pairs) for k in pairs[0]["changed"]}
    shifts={k:rounded(np.median([abs(p["orig"]-p["changed"][k]) for p in pairs])) for k in counts}
    return dict(n=len(pairs),flipped=counts,median_abs_width_change_mm=shifts,pairs=pairs)


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1])),ensure_ascii=False))
