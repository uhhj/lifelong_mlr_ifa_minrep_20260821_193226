"""Paired endpoint predictions under changes to the scalar jaw observation in B3 test episodes."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

MODES = ("Noise05", "C10", "Zero10", "D10")
CONDITIONS = ("recorded", "minus5", "plus5", "30mm", "50mm", "70mm")


def read(p):
    return json.loads(p.read_bytes())


def unit(x):
    return x / np.linalg.norm(x)


def summarize(values):
    return np.percentile(values,[10,50,90]).round(4).tolist()


@torch.inference_mode()
def evaluate(project, mode):
    work = project / "agilex_data_tools"
    sys.path.insert(0,str(work/"piper_test_console_pika_b1_full_v1"))
    from b3_drawer_policy import load,local_actions
    from catalog import catalog
    from i1_eef_ik import fk
    torch.set_num_threads(2)
    root=project/"offline_diagnostics/b3_drawer_state4_20261209"
    cache=root/"cache"
    ar={n:np.load(cache/(n+".npy"),mmap_mode="r") for n in ("images","state","stamps_ns","gap_after")}
    phases={e["episode"]:e["visual_phase_rows"] for e in read(root/"audit/episode_audit.json")}
    episodes=read(cache/"metadata.json")["episodes"]
    def phase(e):
        offset=e["start"]-e["source_rows_inclusive"][0]
        return tuple(offset+phases[e["episode_id"]][k] for k in ("closing","release"))
    directions=[]
    for e in episodes:
        if e["split"]=="train":
            pt=fk(ar["state"][list(phase(e)),:6].astype(float))[0]
            directions.append(unit((pt[1]-pt[0])[:2]))
    axis=unit(np.median(directions,axis=0))
    key=f"B3-Drawer-{mode}-20261210"
    profile=catalog()[key]
    model=load(profile,torch.device("cuda"),work)[0]
    use_state=profile["group"]=="C"
    idx=torch.arange(8,device="cuda").view(1,8)
    start=torch.zeros((1,6),device="cuda")
    zero=torch.zeros((1,7),device="cuda")
    def targets(cond,q):
        obs=model.state_normalized(torch.tensor(q[None],dtype=torch.float32,device="cuda")) if use_state else zero
        arm=model.integrate(start,obs,cond)
        jaw=model.gripper(torch.cat((cond,obs),dim=-1)).float()
        return model.denormalize(torch.cat((arm,jaw.unsqueeze(-1)),dim=-1)).float().cpu().numpy()[0]
    records=[]
    direct_error=0.
    n_control=0
    for e in episodes:
        if e["split"]!="test": continue
        c,r=phase(e)
        previous=None
        for k in range(c,r-7,4):
            if np.any(ar["gap_after"][k-7:k+7]):continue
            x=ar["images"][k-7:k+1].copy()
            q=ar["state"][k].copy()
            rotation=fk(q[:6].astype(float))[1]
            cond_values=[float(q[6]),max(0.,q[6]-5.),q[6]+5.,30.,50.,70.]
            vals=[]
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                cond=model.encode(torch.as_tensor(x,device="cuda"),idx)
                for n,v in enumerate(cond_values):
                    alt=q.copy()
                    alt[6]=v
                    y=targets(cond,alt)
                    if previous is None and n in (0,5):
                        direct=local_actions(model,x[None],alt[None],use_state=use_state)[0]
                        direct_error=max(direct_error,float(abs(direct-y).max()))
                        n_control+=1
                    world=rotation@y[-1,:3].astype(float)
                    vals.append([world[:2]@axis,float(y[-1,6])])
            row=dict(rank=e["reverse_rank"],time=(ar["stamps_ns"][k]-ar["stamps_ns"][c])*1.e-9,
                     k=k,out=np.array(vals),observed=float(q[6]),onset=False)
            if previous is not None and k==previous["k"]+4 and previous["out"][0,0]>5 and row["out"][0,0]>5 and not any(s["onset"] and s["rank"]==row["rank"] for s in records):
                previous["onset"]=True
            records.append(row)
            previous=row
    assert n_control==16 and direct_error<.001
    def group(items):
        ys=np.stack([s["out"] for s in items]); base=ys[:,0,0]; jaw=ys[:,0,1]; output={}
        for j,name in enumerate(CONDITIONS):
            arm=ys[:,j,0]; w=ys[:,j,1]
            output[name]=dict(outward=int(sum(arm>0)),nonoutward=int(sum(arm<=0)),jaw_binary_flips=int(sum((w<50)!=(jaw<50))),
                            jaw_closed=int(sum(w<50)),pull_delta_p10_med_p90_mm=summarize(arm-base),
                            abs_pull_delta_med_mm=round(float(np.median(abs(arm-base))),4),endpoint_p10_med_p90_mm=summarize(arm))
        return dict(n=len(items),episodes=len(set(r["rank"] for r in items)),observed_width_p10_med_p90_mm=summarize([r["observed"] for r in items]),conditions=output)
    onset=[r for r in records if r["onset"]]
    positive=[r for r in records if r["out"][0,0]>0]
    clear=[r for r in records if r["out"][0,0]>5]
    assert len(onset)==8
    if not use_state:assert all(np.max(abs(r["out"]-r["out"][0]))==0 for r in records)
    return dict(profile=key,sha256=profile["sha256"],state_used=use_state,window_count=len(records),
                singleton_parity_checks=n_control,maximum_parity_error=direct_error,axis=axis.round(6).tolist(),
                originally_outward=group(positive),originally_above_5mm=group(clear),onset=group(onset),
                onset_by_episode=[dict(rank=int(r["rank"]),seconds=round(float(r["time"]),4),width=round(r["observed"],3),
                                         endpoint_mm=r["out"][:,0].round(3).tolist(),predicted_width_mm=r["out"][:,1].round(3).tolist()) for r in onset],
                condition_order=list(CONDITIONS))

if __name__=="__main__":
    print(json.dumps(evaluate(Path(sys.argv[1]),sys.argv[2]),allow_nan=False))
