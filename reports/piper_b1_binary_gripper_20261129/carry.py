"""Measure opening proposals only after expert feedback confirms a lift."""
import sys

import numpy as np
import torch

from grip_replay import BinaryVote, legacy_intent, distribution
from train import (HERE, GripHead, archived_inputs, feature_frame, labels,
                   read, sha, stack_features, write)


def carry_metrics(rows):
    eligible=[r for r in rows if r["eligible_frames"]]
    offsets=[r["first_open"]-r["expert_release"] for r in eligible if r["first_open"] is not None]
    return dict(episodes=len(rows),eligible=len(eligible),early=len(offsets),
                early_over_8=sum(x < -8 for x in offsets), offsets=distribution(offsets))


@torch.inference_mode()
def run():
    ip=archived_inputs()
    _,m,_=ip.init()
    weight=HERE/"gripper_head.pt"
    saved=torch.load(weight,map_location="cpu",weights_only=True)
    assert sha(weight)==read(HERE/"training.json")["head_sha256"]
    h=GripHead(saved["input_dim"]).cuda().eval()
    h.load_state_dict(saved["head"],strict=True)
    new=legacy_intent(ip.live/"runner.py")
    s=read(ip.root/"selection.json")
    ids=set(s["selected_ids"])
    groups={
        "train":[(v["id"],ip.rp.load_record(ip.work/"batches/B1_20261123"/v["source"],v["first"]))
                 for v in s["ranking"] if v["id"] in ids],
        "regression":list(ip.subjects("regression")),
        "archive":list(ip.subjects("archive")),
    }
    result={}
    for group,cases in groups.items():
        outcomes={}
        for ep,rec in cases:
            seq=rec["rows"]
            valid=np.array([ip.rp.valid(r) for r in seq])
            clock=np.array([r["sample_monotonic_ns"] for r in seq],dtype=np.int64)
            width=np.array([ip.rp.at(r,"target")[6] if ok else np.nan for r,ok in zip(seq,valid)],
                           dtype=np.float32)
            _, marks=labels(width,clock)
            command,exit_at=marks["confirmed_close"],marks["release"]
            outcome=dict(expert_release=exit_at,expert_lift=None,eligible_frames=0,first_open=None)
            outcomes[ep]=outcome
            if command is None or exit_at is None or command+3>=exit_at:
                continue
            fb=np.array([ip.rp.at(r,"feedback") if ok else [0.]*7 for r,ok in zip(seq,valid)],dtype=float)
            closed=valid & (fb[:,6]<=49.)
            contacts=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(closed,3).all(1))
            contacts=contacts[(contacts>=command)&(contacts<exit_at)]
            if not len(contacts):
                continue
            xyz=ip.xyz(m,fb)
            lifted=np.flatnonzero(closed & (xyz[:,2]>=xyz[contacts[0],2]+15.))
            lifted=lifted[(lifted>contacts[0])&(lifted<exit_at)]
            if not len(lifted):
                continue
            lift=int(lifted[0])
            outcome["expert_lift"]=lift
            frames=np.array([i for i in range(max(lift,7),exit_at) if valid[i-7:i+1].all()
                             and np.all((np.diff(clock[i-7:i+1])>0)&(np.diff(clock[i-7:i+1])<=70_000_000))])
            outcome["eligible_frames"]=len(frames)
            if not len(frames):
                continue
            use=np.unique((frames[:,None]+np.arange(-7,1)).ravel())
            features=[]
            fb_cuda=torch.as_tensor(fb[use],device="cuda",dtype=torch.float32)
            for start in range(0,len(use),64):
                indices=use[start:start+64]
                a=[torch.from_numpy(np.stack([ip.train_rgb(rec["folder"]/"episode0"/"camera"/"color"/role/
                    f"{clock[i]/1e9:.6f}.jpg") for i in indices])).cuda().float().div_(255)
                    for role in ("overhead","wrist")]
                features.append(feature_frame(m.model,*a,fb_cuda[start:start+64]))
            offsets=np.searchsorted(use,frames[:,None]+np.arange(-7,1))
            x=stack_features(m.model,torch.cat(features),fb_cuda,torch.as_tensor(offsets,device="cuda"))
            votes=BinaryVote(new,False,False)
            for i, plan in zip(frames,h(x).ge(0).cpu().numpy()):
                if votes.update(int(clock[i]),plan):
                    outcome["first_open"]=int(i)
                    break
        result[group]=outcomes
        print(group,carry_metrics(list(outcomes.values())),flush=True)
    metrics={label:carry_metrics(list(v.values())) for label,v in result.items()}
    metrics["heldout"]=carry_metrics(list(result["regression"].values())+list(result["archive"].values()))
    write("carry.json",dict(groups=metrics,outcomes=result))


if __name__=="__main__":
    run()
