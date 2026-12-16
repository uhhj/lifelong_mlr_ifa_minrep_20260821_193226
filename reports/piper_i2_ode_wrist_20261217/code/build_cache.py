"""Build the I2 training view from the audited, immutable source episodes."""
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
QUOTAS={"train":(44,6),"val":(7,1),"test":(7,1)}

def read(path):return json.loads(path.read_bytes())
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def input_table(work):
    source=[]
    for ep,h1,h2,bounds,trim in read(work/'prior.json'):
        if ep[9:15] in ('182711','184454'):
            continue
        source.append(dict(episode=ep,batch=BATCHES[0],source_summary_sha256=h1,source_alignment_sha256=h2,span=bounds,trim=trim))
    extra=[json.loads(x)for x in (work/'extra.jsonl').read_bytes().splitlines()]
    assert len(extra)==10
    for rec in extra:
        assert not rec['errors'] and rec['task']=='I2'
        rec['batch']=BATCHES[1]
        source.append(rec)
    return source

def prepare(project, recordings, work):
    source=input_table(work)
    marks={x[0]:x[2]for x in read(work/'spans.json')}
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
        assert (meta["task"],meta["description"],meta["outcome"])==("I2","拉开抽屉，放入木块，关上抽屉","success")
        manifests.append(dict(episode=name,outcome=meta["outcome"],**sources))
        rows=[json.loads(line) for line in (path/"alignment.jsonl").read_bytes().splitlines()]
        assert len(rows)==meta["pairs"]
        lo,hi=t["span"]
        m=make_masks(rows,lo,hi)
        assert m["counts"]["valid_pair_rows"]==hi-lo+1
        assert m["ranges"]["strict8x8"]
        events=marks[name[9:15]]
        assert len(events)==3 and lo<events[0][0]<events[1][0]<events[2][0]<hi
        poses[name]=vectors(rows,"feedback")[lo,:6]
        entry=dict(episode=name,reverse_rank=rank,group=t["batch"],raw_pairs=len(rows),
            decision="accepted",training_rows_inclusive=[lo,hi],source_hashes=sources,mask=m,
            original_outcome="success",original_task="I2",
            visual_phase_rows=events,source_trim=t["trim"])
        audit.append(entry)
        candidates.append(dict(id=name,reverse_rank=rank,group=t["batch"],source_rows_inclusive=[lo,hi],
            valid_8x8_anchors=m["ranges"]["strict8x8"],optional_startup_anchor=m["startup_anchor"],
            gripper_negative=m["ranges"]["gripper_negative"],gripper_terminal=m["ranges"]["gripper_terminal"]))

    audit_dir=work/"audit"
    audit_dir.mkdir()
    for filename,obj in (("episode_audit.json",audit),("train_candidates.json",candidates),("source_fingerprints.json",manifests)):
        b1data.write(audit_dir/filename,obj)
    ids=choose(candidates,poses)
    sel=dict(seed=42,splits=ids,
        reserve_ids=sorted(set(poses)-{r["id"] for a in ids.values() for r in a}),
        selection_method="Stratify each collection by the first principal component of standardized first retained six-axis feedback. Draw one validation and one test per stratum. Use spatial medoids among the remainder.",
        candidate_index_sha256=digest(audit_dir/"train_candidates.json"))
    assert len(sel["reserve_ids"])==6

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
        for quartile in np.array_split(order,QUOTAS["val"][j]):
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



if __name__=='__main__':
    work=Path(__file__).resolve().parents[1]
    project=work.parents[1]
    prepare(project,project/'agilex_data_tools/recordings',work)
