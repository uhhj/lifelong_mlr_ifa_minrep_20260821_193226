"""Recompute the published comparison from the complete training receipts."""
import argparse
import json
from pathlib import Path
from statistics import median

from verify_prep import verify


def read(path):
    return json.loads(path.read_bytes())


def verify_experiment(root):
    prepared=verify(root)
    audit=read(root/"final_audit.json")
    assert audit["matched_sampling_epochs"]==50
    assert audit["source_entries_verified"]==prepared["source"]==110
    modes=("full","noise","zero","none")
    baseline=None
    test_ranks=None
    output={}
    for mode in modes:
        d=root/mode
        val=read(d/"validation_scores.json")
        history=read(d/"history.json")
        lock=read(d/"selection.json")
        test=read(d/"test_results.json")
        assert [r["steps"] for r in history]==list(range(321,16051,321))
        assert [r["epoch"] for r in val]==list(range(5,51,5))
        assert lock==test["locked"]==audit["figures"][mode]["winner"]
        records=[(r["rows"],r["sample_counts"],r["sampling_sha256"]) for r in history]
        if baseline is None:
            baseline=records
        else:
            assert records==baseline
        plan=read(d/"preflight.json")
        assert [(r["rows"],r["sample_counts"]) for r in history]==[(r["rows"],r["count"]) for r in plan["epoch_plan"]]
        totals=[sum(r["sample_counts"][i] for r in history) for i in range(2)]
        assert sum(totals)==512150 and totals==read(d/"sampling.json")["counts"]==audit["sampling"]["counts"]
        best=min(val,key=lambda x:tuple(x[k] for k in lock["rule"]))
        assert lock["scores"]==[best[k] for k in lock["rule"]] and best["epoch"]==lock["epoch"] and best["weight"]==lock["weight"]
        rows=test["episodes"]
        ranks=[r["rank"] for r in rows]
        if test_ranks is None:
            test_ranks=ranks
        assert ranks==test_ranks and len(ranks)==8
        summary=test["summary"]
        assert summary==audit["figures"][mode]["test"]
        for k in ("approach_mm","endpoint_mm","rotation_deg","pull_mm"):
            assert summary[k]==round(median(r[k] for r in rows),6)
        for lead in ("pull_toward","pull_windows"):
            original="pull_direction_toward" if lead=="pull_toward" else "pull_direction_windows"
            assert summary[lead]==sum(r[original] for r in rows)
        for phase in ("close","release"):
            scored=[r["gripper"][phase] for r in rows if phase in r["gripper"] and r["gripper"][phase]["covered"]]
            assert summary[phase]["scored"]==len(scored) and summary[phase]["hits"]==sum(x["hit"] for x in scored)
        output[mode]={"selected":lock["epoch"],"validation_approach_mm":best["approach_mm"],"test":summary}
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    print(json.dumps(verify_experiment(p.parse_args().report),indent=2))
