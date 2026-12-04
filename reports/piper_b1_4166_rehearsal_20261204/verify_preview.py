"""Use only archived predictions, cached demonstrations and accepted USB feedback."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m);return m
def lines(p): return [json.loads(l) for l in p.open("rb")]
def main(work, installed, old, trial, bench, out):
    new=module("validated_preview",installed/"binary17.py")
    baseline=module("original_preview",old/"binary17.py")
    catalog=module("read_catalog",installed/"catalog.py" if (installed/"catalog.py").exists() else old/"catalog.py")
    profile=json.loads((installed/"profiles.json").read_bytes())["B1-native-roi74-six-20261204"]
    assert profile["execution_mode"]=="native_six" and profile["duration"]==15
    results={}
    log=lines(trial.with_suffix(".jsonl"))
    rows=[r for r in log if r["event"]=="prediction" and r.get("mode")=="execute"]
    t0=next(r["mono_ns"] for r in log if r["event"]=="start")
    assert len(rows)==448 and not any(r["pika_write_sent"] for r in rows)
    old_profile=json.loads((old/"profiles.json").read_bytes())["B1-native-roi74-six-20261204"]
    assert old_profile["start_range"]==profile["start_range"]
    assert {k:v for k,v in profile.items() if k!="rehearsal_start_reference"}==old_profile
    def edges(mod,t,w):
        channel=mod.Binary17()
        channel.confirm_open_start(66.)
        events=[]
        for j,(stamp,mm) in enumerate(zip(t,w)):
            stamp=int(stamp);goal=channel.next_target(float(mm),stamp,trusted=True)
            if goal is not None:
                channel.written(goal,stamp);events.append((j,goal,stamp))
        return events
    stamps=[r["stamp"] for r in rows];widths=[r["ode_raw_target"][6] for r in rows]
    for name,mod in [("baseline",baseline),("configured",new)]:
        results[name]=[dict(frame=j,mm=g,time_s=round((stamp-t0)/1e9,4)) for j,g,stamp in edges(mod,stamps,widths)]
    pr=new.Binary17Preview()
    arr=[pr.observe(("execute",t0),r["stamp"],r["p"][6],r["q"][6]) for r in rows]
    assert all(a["ready"] and a["physical_release_confirmed"] is None for a in arr)
    assert [(i,r["virtual_goal_mm"]) for i,r in enumerate(arr) if r["virtual_goal_mm"] is not None]==[(r["frame"],r["mm"]) for r in results["configured"]]
    cache=work/"offline_diagnostics/b1_native_roi_imagenet74_20261203/ode_cache"
    t=np.load(cache/"stamps_ns.npy",mmap_mode="r");c=np.load(cache/"command.npy",mmap_mode="r")
    q=np.load(cache/"state.npy",mmap_mode="r");eps=json.loads((cache/"metadata.json").read_bytes())["episodes"]
    matched={}
    for name,mod in [("baseline",baseline),("configured",new)]:
        counts=Counter()
        episode_counts=[]
        for ep in eps:
            a,b=ep["start"],ep["stop"]
            n_edges=len(edges(mod,t[a:b],c[a:b,6]))
            counts[n_edges]+=1
            episode_counts.append(n_edges)
            if ep["id"]==profile["rehearsal_start_reference"]["episode"]:
                assert not catalog.outside_start(q[a],profile)
        results[name+"_expert_command_edges"]=dict(sorted(counts.items()))
        matched[name]=episode_counts
    results["experts_with_unchanged_edge_count"]=sum(x==y for x,y in zip(matched["baseline"],matched["configured"]))
    assert results["experts_with_unchanged_edge_count"]==len(eps)==74
    actions=lines(bench/"wire_targets.jsonl")
    samples=[(x[0],1,x) for x in (json.loads(l) for l in (bench/"accepted.jsonl").open("rb"))]
    timeline=sorted(samples+[(r["wall_ns"],0,None) for r in lines(bench/"guard.jsonl") if r["event"]=="strict_hold"])
    release=[]
    raw_release=[r for r in actions if abs(r["target"]-66)<.03]
    for op in raw_release:
        issued=op["ns"]
        limit=next((r["ns"] for r in actions if r["ns"]>issued),2**63)
        checker=new.ReleaseFeedback(issued); first=None
        for ns,_,sample in timeline:
            if not issued<ns<limit:continue
            if sample is None:
                checker.observe(ns,0,0,accepted=False,enabled=False)
                continue
            _,mm,angle,speed,volts,st,current=sample
            if first is None and mm>=42.:first=(ns-issued)/1e6
            if checker.observe(ns,mm,speed,accepted=True,enabled=st=="0x40"):
                release.append(dict(first_42_mm_ms=round(first,3),confirmed_open_ms=round((ns-issued)/1e6,3),mm=round(mm,3)));break
    assert len(raw_release)==len(release)==5 and all(x["confirmed_open_ms"]>x["first_42_mm_ms"] for x in release)
    results["measured_release"]=release
    assert results["configured_expert_command_edges"]==results["baseline_expert_command_edges"]
    assert len(results["configured"])==3
    assert new.ReleaseFeedback(10).observe(10,66,0,accepted=True,enabled=True) is False
    check=new.ReleaseFeedback(0)
    for n in range(1,81,10):
        assert not check.observe(n*1_000_000,66,0,accepted=True,enabled=True)
    assert not check.observe(85_000_000,66,0,accepted=False,enabled=True)
    for n in range(91,182,10):
        assert not check.observe(n*1_000_000,66,0,accepted=True,enabled=True)
    assert check.observe(191_000_000,66,0,accepted=True,enabled=True)
    results["weight_sha256"]=profile["sha256"]
    results["recorded_execute_count"]=len(rows)
    results["passive_release_confirmations"]=sum(r["physical_release_confirmed"] is True for r in arr)
    results["profile_sha256"]=hashlib.sha256((installed/"profiles.json").read_bytes()).hexdigest()
    results["channel_sha256"]=hashlib.sha256((installed/"binary17.py").read_bytes()).hexdigest()
    out.write_bytes((json.dumps(results,indent=2,allow_nan=False)+"\n").encode())
    print(json.dumps(results))
if __name__=="__main__": main(*map(Path,sys.argv[1:]))
