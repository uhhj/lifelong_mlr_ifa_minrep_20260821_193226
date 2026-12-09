"""Verify the published B1 clean-state evidence using the baseline report."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def read(folder, name):
    return json.loads((folder/name).read_bytes())


def verify(root, baseline):
    pre = read(root,"preflight.json")
    old_pre = read(baseline,"training_preflight.json")
    assert pre["verified"] and pre["epoch_plan"]==old_pre["epoch_plan"]
    assert pre["relative_label_sha256"]==old_pre["relative_label_sha256"]
    a,b=old_pre["protocol"],pre["protocol"]
    assert {k:v for k,v in a.items() if k not in ("group","trainer")}=={k:v for k,v in b.items() if k not in ("group","trainer","observation")}
    assert b["group"]=="C" and b["observation"]=="clean normalized measured q7"
    source=read(root,"source_identity.json")
    for name,code in source["code"].items():
        assert sha256((root/"code"/name).read_bytes()).hexdigest()==code["state_variant"]
        assert sha256((baseline/name).read_bytes()).hexdigest()==code["original"]
    assert read(root,"split.json")==read(baseline,"fixed_split.json")
    counts=Counter(e["group"] for e in read(root,"split.json")["splits"]["train"])
    assert [counts[x] for x in b["grouping"]]==[20,17,13]
    smoked=read(root,"smoke.json")
    assert smoked["passed"] and smoked["ema_reload"] and smoked["protocol"]==b
    assert smoked["joints_max_change"]>0 and smoked["gripper_max_change"]>0 and smoked["prior_max_change"]==0
    assert smoked["batch"]["n"]==32 and smoked["validation_batch"]==8 and min(smoked["batch"]["vision"])>0
    old=read(baseline,"history.json")
    new=read(root,"history.json")
    assert len(old)==len(new)==50 and old[-1]["steps"]==new[-1]["steps"]==16_050
    totals=[sum(row["sample_counts"][i] for row in new) for i in range(3)]
    for a,b in zip(old,new):
        assert tuple(a[k] for k in ("epoch","rows","steps","sample_counts","sampling_sha256"))==tuple(b[k] for k in ("epoch","rows","steps","sample_counts","sampling_sha256"))
    audited=read(root,"final_audit.json")
    assert audited["sampling"]["counts"]==totals and sum(totals)==512_150 and audited["identical_sampling_epochs"]==50
    val=read(root,"validation_scores.json")
    assert [r["epoch"] for r in val]==list(range(5,51,5))
    lock=read(root,"selection.json")
    winner=min(val,key=lambda r:tuple(r[k] for k in lock["rule"]))
    assert winner["epoch"]==lock["epoch"]==audited["selected_epoch"] and winner["weight"]==lock["weight"]==audited["checkpoint_sha256"]
    results={name:read(folder,"test_results.json") for name,folder in (("baseline",baseline),("state",root))}
    assert [r["reverse_rank"] for r in results["baseline"]["outcomes"]]==[r["reverse_rank"] for r in results["state"]["outcomes"]]
    assert results["state"]["locked"]==lock
    assert results["baseline"]["wrist_swap"]["n"]==results["state"]["wrist_swap"]["n"]
    for name,row in results.items():
        wrist=row["wrist_swap"]
        assert sum(wrist[k] for k in ("toward_gt1","away_gt1","within_1"))==wrist["n"]
        assert row["summary"]==audited["test_summaries"][name]
        assert all(wrist[k]==v for k,v in audited["wrist_swap"][name].items())
    return dict(updates=audited["updates"],cache_files_verified=audited["cache_files_verified"],
                selected_epoch=winner["epoch"],test_episodes=len(results["state"]["outcomes"]),sampling_totals=totals)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("result",type=Path)
    ap.add_argument("baseline",type=Path)
    args=ap.parse_args()
    print(json.dumps(verify(args.result,args.baseline),ensure_ascii=False))
