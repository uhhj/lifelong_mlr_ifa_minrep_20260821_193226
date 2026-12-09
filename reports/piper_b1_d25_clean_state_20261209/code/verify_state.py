"""Verify this B1 run uses the exact D25 cache, schedule and frozen dependencies."""
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys

from prepare_state import digest, read, write, BASELINE, RUN


def verify_inputs(project, preflight):
    base = project/"offline_diagnostics"
    baseline, run = base/BASELINE, base/RUN
    source = read(run/"source_identity.json")
    cache = run/"cache"
    assert cache.resolve() == (baseline/"cache").resolve()
    assert digest(cache/"preflight.json")==source["cache_manifest_sha256"]
    assert digest(cache/"selection.json")==source["split_manifest_sha256"]
    files = read(cache/"preflight.json")["hashes"]
    assert all(digest(cache/name)==h for name,h in files.items())
    for item in source["protected"]:
        assert digest(project/item["file"])==item["sha256"]
    for name,pair in source["code"].items():
        assert digest(baseline/"code"/name)==pair["original"]
        assert digest(run/"code"/name)==pair["state_variant"]
    assert digest(project/"agilex_data_tools/piper_test_console_pika_b1_full_v1/wrist_camera.json")==source["evaluation_camera_sha256"]
    if preflight:
        a=read(baseline/"preflight.json")
        b=read(run/"preflight.json")
        assert b["verified"]
        assert {k:v for k,v in a.items() if k!="protocol"}=={k:v for k,v in b.items() if k!="protocol"}
        # Architecture, ImageNet initialization, split hashes, optimizer, seed and EMA are unchanged.
        assert {k:v for k,v in a["protocol"].items() if k not in ("group","trainer")} == {
            k:v for k,v in b["protocol"].items() if k not in ("group","trainer","observation")}
        assert b["protocol"]["group"]=="C" and b["protocol"]["observation"]=="clean normalized measured q7"
    return baseline,run,len(files)


def verify_results(project):
    baseline,run,n_files=verify_inputs(project, True)
    old=read(baseline/"D/history.json")
    new=read(run/"C/history.json")
    training=read(run/"C/status.json")
    smoke=read(run/"smoke/pass.json")
    assert training["stage"]=="complete" and training["steps"]==16_050 and len(old)==len(new)==50
    assert smoke["passed"] and smoke["joints_max_change"]>0 and smoke["gripper_max_change"]>0 and smoke["prior_max_change"]==0
    for a,b in zip(old,new):
        for k in ("epoch","steps","rows","sample_counts","sampling_sha256"):
            assert a[k]==b[k]
        file=run/"C/sampling"/f"epoch_{b['epoch']:03d}.json"
        assert digest(file)==b["sampling_sha256"]
    checks=read(run/"evaluation/validation_scores.json")
    lock=read(run/"evaluation/selection.json")
    chosen=min(checks,key=lambda r:tuple(r[k] for k in lock["rule"]))
    assert [row["epoch"] for row in checks]==list(range(5,51,5))
    assert digest(run/"evaluation/validation_scores.json")==lock["validation_sha256"]
    assert chosen["epoch"]==lock["epoch"] and chosen["weight"]==lock["weight"]
    for name,hash_value in training["sha"].items():
        assert digest(run/"C"/name)==hash_value
    assert training["sha"][f"ema_{chosen['epoch']:03d}.pt"]==chosen["weight"]
    a,b=[read(r/"evaluation/test_results.json") for r in (baseline,run)]
    assert b["locked"]==lock and b["split"]==a["split"]=="test"
    assert [v["reverse_rank"] for v in a["outcomes"]]==[v["reverse_rank"] for v in b["outcomes"]]
    w=b["wrist_swap"]
    assert w["n"]==a["wrist_swap"]["n"] and [s["n"] for s in w["per_stage"]]==[s["n"] for s in a["wrist_swap"]["per_stage"]]
    assert w["toward_gt1"]+w["away_gt1"]+w["within_1"]==w["n"]
    record=dict(verified_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        selected_epoch=chosen["epoch"],checkpoint_sha256=chosen["weight"],updates=training["steps"],cache_files_verified=n_files,
        identical_sampling_epochs=len(new), sampling=read(run/"C/sampling_totals.json"), selection_rule=lock["rule"],
        test_summaries={name: v["summary"] for name,v in (("baseline",a),("state",b))},
        wrist_swap={name:{k:v["wrist_swap"][k] for k in ("n","toward_gt1","away_gt1","within_1","signed_median_mm")} for name,v in (("baseline",a),("state",b))})
    write(run/"final_audit.json",record)
    return record


if __name__=="__main__":
    project=Path(sys.argv[1])
    mode=sys.argv[2]
    if mode=="final":
        print(json.dumps(verify_results(project),ensure_ascii=False))
    else:
        assert mode in ("before","preflight")
        _,_,n=verify_inputs(project,mode=="preflight")
        print(json.dumps(dict(stage=mode,verified_cache_files=n)))
