"""Replay the successful reference observations through C10 and its binary output mapping."""
import json,sys
from pathlib import Path
import numpy as np
import torch


def check(project):
    tools=project/"agilex_data_tools"
    sys.path.insert(0,str(tools/"piper_test_console_pika_b1_full_v1"))
    from catalog import catalog
    from b3_drawer_policy import load,local_actions
    cache=project/"offline_diagnostics/b3_drawer_state4_20261209/cache"
    p=catalog()["B3-Drawer-C10-20261210"]
    model=load(p,torch.device("cuda"),tools)[0]
    eps=json.loads((cache/"metadata.json").read_bytes())["episodes"]
    j,ep=next((j,e) for j,e in enumerate(eps) if e["episode_id"]=="20261209_203552_2572636")
    arrays={k:np.load(cache/(k+".npy"),mmap_mode="r") for k in ("images","state","command","stamps_ns","prefix","gap_after")}
    lo,hi=ep["start"],ep["stop"]
    assert not arrays["gap_after"][lo:hi-1].any()
    assert json.loads((cache/"startup.json").read_bytes())[j]["status"]=="eligible"
    series=[]
    for i in range(lo,hi,8):
        x=(np.concatenate([arrays["prefix"][j],arrays["images"][lo:lo+1]]) if i==lo else arrays["images"][i-7:i+1])[None]
        q=np.array(arrays["state"][i],dtype=np.float32)[None]
        y=local_actions(model,x,q,use_state=True)[0,:hi-i,6]
        series.extend(y.tolist())
    def events(values):
        out=[]
        for i,w in enumerate(values):
            target=30 if w<50 else 70
            if not out or target!=out[-1]["target"]:
                out.append({"time_s":round((arrays["stamps_ns"][lo+i]-arrays["stamps_ns"][lo])*1e-9,3),"target":target})
        return out
    return {"episode":ep["episode_id"],"model_events":events(series),
            "expert_events":events(arrays["command"][lo:hi,6]),"start_prediction_mm":round(series[0],3)}


if __name__=="__main__":
    print(json.dumps(check(Path(sys.argv[1]))))
