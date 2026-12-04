"""Separate the ODE integration anchor from observation conditioning on a recorded trial."""
from pathlib import Path
import json
import runpy
import sys

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def as_tensors(inputs):
    data = {k: torch.from_numpy(np.ascontiguousarray(v)).cuda()[None].float() for k,v in inputs.items()}
    for k in ("overhead", "wrist"):
        data[k] /= 255.
    return data


def encoder_view(model, inputs, key):
    image = as_tensors(inputs)[key].flatten(0, 1)
    actual, offsets = model._crop(image, key)
    x, y = offsets[-1].cpu().numpy().astype(int)
    h, w = actual.shape[-2:]
    raw = image[-1,:,y:y+h,x:x+w]
    mean = raw.new_tensor([.485,.456,.406])[:,None,None]
    std = raw.new_tensor([.229,.224,.225])[:,None,None]
    err = float(torch.max(torch.abs((raw-mean)/std-actual[-1])))
    assert err <= 1.e-5
    pixels = torch.round(255*(actual[-1]*std+mean)).clamp(0,255).byte()
    return pixels.permute(1,2,0).contiguous().cpu().numpy(),err


def evaluate(v):
    out, model = v["out"], v["model"]
    xyz, lat = v["xyz"],v["lat"]
    # Use the original low-level integrator to vary a0 independently.
    integrate = super(type(model), model).predict_action
    def endpoint(inputs, anchor):
        data = as_tensors(inputs)
        q0 = torch.as_tensor(np.array(anchor,copy=True),dtype=torch.float32,device="cuda").reshape(1,7)
        chunk = integrate(data,a0=q0,eps=torch.zeros_like(q0))["action"][0].cpu().numpy()
        return chunk, float(xyz(chunk)[-1,:2]@lat)
    effects=[]
    check={}
    ref_ids=v["groups"]["nearest74"]
    for i in (0,11):
        stamp=v["obs"][i]["stamp"]
        live=v["field_input"](stamp)
        q0=live["agent_pos"][-1]
        base_chunk,y=endpoint(live,q0)
        assert np.array_equal(base_chunk,v["plan"](stamp))
        for mode in ("elapsed","height"):
            pics=[("Field",live)]
            for eid in ref_ids:
                d=v["demos"][eid]
                j=int(d["ix"][i]) if mode=="elapsed" else int(np.argmin(abs(d["pts"][:d["close"]+1,2]-v["positions"][i,2])))
                donor=v["donor_input"](eid,j)
                pics.append((eid.split("_")[1],donor))
                qd=donor["agent_pos"][-1]
                different=dict(live,agent_pos=donor["agent_pos"])
                # Field images remain unchanged for all four branches.
                _,condition=endpoint(different,q0)
                _,anchor=endpoint(live,qd)
                joint,both=endpoint(different,qd)
                assert np.array_equal(joint,v["predict"](different))
                delta_q=float((xyz(qd)-xyz(q0))[0,:2]@lat)
                effects.append(dict(frame=i,time_s=float(v["t"][i]),pairing=mode,expert_id=eid,expert_index=j,
                    change_condition_only_mm=condition-y,change_anchor_only_mm=anchor-y,change_both_mm=both-y,
                    change_starting_tcp_mm=delta_q,interaction_mm=both-condition-anchor+y))
            fig,ax=plt.subplots(4,4,figsize=(10,7.5),layout="constrained")
            colors={}
            for col,(name,hist) in enumerate(pics):
                ax[0,col].set_title(name)
                for j,key in enumerate(("overhead","wrist")):
                    frame,err=encoder_view(model,hist,key)
                    if col==0: colors[key]=frame
                    assert frame.shape[:2]==((176,272) if key=="overhead" else (112,112))
                    ax[j,col].imshow(frame)
                    ax[j+2,col].imshow(np.round(frame*.5+colors[key]*.5).astype(np.uint8))
                    check[key]=max(check.get(key,0.),err)
            for a in ax.flat:a.set_xticks([]);a.set_yticks([])
            for a,label in zip(ax[:,0],("Overhead 272 x 176","Wrist 112 x 112","Overhead overlay","Wrist overlay")):a.set_ylabel(label)
            fig.suptitle(f"Encoder RGB pixels | {v['t'][i]:.3f} s | matched by {mode}")
            fig.savefig(out/f"encoder_{i}_{mode}.png",dpi=120)
            plt.close(fig)
    # How unusual was this start even before choosing any later reference by phase?
    start=v["states"][0]
    points=[]
    for eid,g in v["meta_by"].items():
        q=v["qs"][g["start"]]
        xyzdelta=(xyz(q)-xyz(start))[0]
        qdelta=np.rad2deg(start[:6]-q[:6])
        wood=v["point"][eid]["uv"]
        points.append(dict(id=eid,block_sep_px=float(np.linalg.norm(np.array(wood)-v["uv"])),
                      start_tcp_distance_mm=float(np.linalg.norm(xyzdelta)),start_joint_rms_deg=float(np.sqrt(np.mean(qdelta**2))),
                      max_joint_abs_deg=float(np.abs(qdelta).max()),delta_deg=qdelta.tolist()))
    med={}
    for i in (0,11):
        for mode in ("elapsed","height"):
            rows=[r for r in effects if r["frame"]==i and r["pairing"]==mode]
            med[f"{i}_{mode}"]={k:float(np.median([r[k] for r in rows])) for k in rows[0] if k.endswith("_mm")}
    return dict(checkpoint_sha256=v["weight"],original_raw_exact=True,network_mean_std_max_error=check,
                effects=effects,median_over_three=med,
                closest_start_of_all74_by_joint_rms=min(points,key=lambda r:r["start_joint_rms_deg"]),
                closest_start_of_all74_by_tcp=min(points,key=lambda r:r["start_tcp_distance_mm"]),
                matched_layout_starts=[p for p in points if p["id"] in ref_ids])


if __name__=="__main__":
    # The original replay consumes the five documented archive arguments and never opens devices.
    values=runpy.run_path(str(Path(__file__).with_name("replay.py")))
    with torch.inference_mode():
        result=evaluate(values)
    (values["out"]/"anchor_checks.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
