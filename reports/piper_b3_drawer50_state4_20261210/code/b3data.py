"""Build the B3 training view from the audited, immutable source episodes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

import b1data
from masking import make_masks, vectors


BATCHES=("第一批","第二批")
QUOTAS={"train":(24,26),"val":(4,4),"test":(4,4)}
EXCLUDED_CLOCK="232510"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edges(rows, technical):
    n=len(rows)
    first=technical["first_valid_target"]
    lo=technical["trim"]["initial_idle"][1]+1 if technical["trim"]["initial_idle"] else first
    idle=technical["trim"]["terminal_idle"]
    hi=idle[0]-1 if idle else n-1
    assert 0 <= first <= lo < hi < n
    events=technical["events"]
    assert lo <= events["closing"] < events["release"] <= hi
    return lo,hi


def prepare(project, recordings, work):
    source=read(work/"code/quality_input.json")
    assert Counter((r["batch"],r["outcome"]) for r in source)=={
        (BATCHES[0],"success"):43,(BATCHES[0],"failed"):10,
        (BATCHES[1],"success"):48,(BATCHES[1],"failed"):9}
    assert len(source)==len({r["episode"] for r in source})==110
    excluded=[r for r in source if r["episode"][9:15]==EXCLUDED_CLOCK]
    assert len(excluded)==1 and excluded[0]["outcome"]=="failed"
    audit=[]
    candidates=[]
    poses={}
    manifests=[]
    for rank,t in enumerate(reversed(source),1):
        name=t["episode"]
        path=recordings/name
        sources=dict(summary_sha256=digest(path/"episode_summary.json"),alignment_sha256=digest(path/"alignment.jsonl"))
        assert sources=={k:t["source_"+k] for k in sources}
        meta=read(path/"episode_summary.json")
        assert (meta["task"],meta["description"],meta["outcome"])==("B3","拉开抽屉",t["outcome"])
        manifests.append(dict(episode=name,outcome=meta["outcome"],**sources))
        if t["outcome"]!="success":
            continue
        assert not t["errors"] and not t["internal_invalid_targets"] and name[9:15]!=EXCLUDED_CLOCK
        rows=[json.loads(line) for line in (path/"alignment.jsonl").read_bytes().splitlines()]
        assert len(rows)==t["pairs"]
        lo,hi=edges(rows,t)
        m=make_masks(rows,lo,hi)
        assert m["counts"]["valid_pair_rows"]==hi-lo+1
        assert m["ranges"]["strict8x8"]
        assert not any(lo<=g["left"]<hi for g in t["gaps_over_80ms"])
        poses[name]=vectors(rows,"feedback")[lo,:6]
        entry=dict(episode=name,reverse_rank=rank,group=t["batch"],raw_pairs=len(rows),
            decision="accepted",training_rows_inclusive=[lo,hi],source_hashes=sources,mask=m,
            original_outcome="success",original_task="B3",
            visual_phase_rows=t["events"],source_trim=t["trim"])
        audit.append(entry)
        candidates.append(dict(id=name,reverse_rank=rank,group=t["batch"],source_rows_inclusive=[lo,hi],
            valid_8x8_anchors=m["ranges"]["strict8x8"],optional_startup_anchor=m["startup_anchor"],
            gripper_negative=m["ranges"]["gripper_negative"],gripper_terminal=m["ranges"]["gripper_terminal"]))

    audit_dir=work/"audit"
    audit_dir.mkdir()
    for filename,obj in (("episode_audit.json",audit),("train_candidates.json",candidates),("source_fingerprints.json",manifests)):
        b1data.write(audit_dir/filename,obj)
    ids=choose(candidates,poses)
    assert set(r["id"] for s in ids.values() for r in s).isdisjoint(r["episode"] for r in excluded)
    sel=dict(seed=42,splits=ids,
        reserve_ids=sorted(set(poses)-{r["id"] for a in ids.values() for r in a}),
        selection_method="Stratify each collection by the first principal component of standardized first retained six-axis feedback. Draw one validation and one test per quartile. Use spatial medoids among the remainder.",
        candidate_index_sha256=digest(audit_dir/"train_candidates.json"))
    assert len(sel["reserve_ids"])==25

    dirs=project/"offline_diagnostics"
    args=SimpleNamespace(recordings=recordings,audit=audit_dir,geometry=dirs/"i1_train50_ode_eef_abcd_20261208/code",base=dirs/"i1_ode_v3_bc_20261207/code")
    with TemporaryDirectory(dir=work,prefix=".cache-building-") as folder:
        stage=Path(folder)/"cache"
        stage.mkdir()
        b1data.build(args,stage,sel)
        stage.rename(work/"cache")

    counts=Counter()
    for rec in audit:
        counts.update(rec["mask"]["counts"])
    b1data.write(work/"data_summary.json",dict(counts=dict(counts),source_episodes=len(manifests),eligible_episodes=len(audit),split={k:len(v) for k,v in ids.items()},reserve=len(sel["reserve_ids"])))
    for old in manifests:
        p=recordings/old["episode"]
        assert digest(p/"episode_summary.json")==old["summary_sha256"]
        assert digest(p/"alignment.jsonl")==old["alignment_sha256"]


def choose(candidates, poses):
    result={s:[] for s in QUOTAS}
    rng=np.random.default_rng(42)
    for j,batch in enumerate(BATCHES):
        group=sorted((r for r in candidates if r["group"]==batch),key=lambda r:r["id"])
        values=np.stack([poses[r["id"]] for r in group])
        centered=values-np.mean(values,axis=0)
        scaled=centered/np.maximum(np.std(values,axis=0),1.)
        _,axes=np.linalg.eigh(scaled.T@scaled)
        axis=axes[:,-1]
        if axis[np.argmax(abs(axis))]<0:
            axis=-axis
        order=np.argsort(scaled@axis,kind="stable")
        held=set()
        def entry(i):
            return dict(id=group[i]["id"],reverse_rank=group[i]["reverse_rank"],group=batch,start_xy_px=None)
        for quartile in np.array_split(order,4):
            v,t=[int(i) for i in rng.choice(quartile,2,replace=False)]
            result["val"].append(entry(v))
            result["test"].append(entry(t))
            held.update((v,t))
        # Reuse the B1 farthest-first medoid rule in six standardized joint dimensions.
        remaining=[dict(index=i, start_xy_px=scaled[i]) for i in range(len(group)) if i not in held]
        result["train"].extend(entry(z["index"]) for z in b1data.deterministic_representatives(remaining,QUOTAS["train"][j]))
    sets=[]
    for split, subset in result.items():
        subset.sort(key=lambda r:r["id"])
        assert tuple(sum(r["group"]==b for r in subset) for b in BATCHES)==QUOTAS[split]
        sets.extend(r["id"] for r in subset)
    assert len(sets)==len(set(sets))==66
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("project","recordings","work"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    prepare(a.project,a.recordings,a.work)
