"""Check the B3 preflight package, source identities, masks and locked split."""
import argparse
from collections import Counter
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def verify(root):
    source=read(root/"source_fingerprints.json")
    audit=read(root/"episodes.json")
    split=read(root/"fixed_split.json")
    dataset=read(root/"data_summary.json")
    ready=read(root/"cache_preflight.json")
    assert len(source)==110 and Counter(r["outcome"] for r in source)=={"success":91,"failed":19}
    assert len(audit)==91 and len({r["episode"] for r in audit})==91
    assert len({r["episode"] for r in source})==110
    inverse={r["episode"]:r for r in source}
    trusted={r["episode"]:r for r in audit}
    for r in audit:
        x=inverse[r["episode"]]
        assert x["outcome"]=="success" and r["original_outcome"]=="success" and r["original_task"]=="B3"
        assert all(r["source_hashes"][k]==x[k] for k in ("summary_sha256","alignment_sha256"))
        assert r["episode"][9:15]!="232510"
        a,b=r["training_rows_inclusive"]
        assert r["mask"]["counts"]["kept_rows"]==b-a+1
        assert r["mask"]["counts"]["valid_pair_rows"]==b-a+1
        gaps=[i for lo,hi in r["mask"]["ranges"]["gap_after"] for i in range(lo,hi+1)]
        for lo,hi in r["mask"]["ranges"]["strict8x8"]:
            assert a+7<=lo<=hi<=b-7 and all(g<lo-7 or g>hi+6 for g in gaps)
    selected=[]
    for k,counts in (("train",[24,26]),("val",[4,4]),("test",[4,4])):
        rows=split["splits"][k]
        assert sum(counts)==len(rows)==ready["splits"][k]["episodes"]
        assert [sum(r["group"]==g for r in rows) for g in ("第一批","第二批")]==counts
        assert all(r["id"] in trusted for r in rows)
        assert sum(trusted[r["id"]]["mask"]["counts"]["kept_rows"] for r in rows)==ready["splits"][k]["frames"]
        assert sum(trusted[r["id"]]["mask"]["counts"]["strict8x8_windows"] for r in rows)==ready["splits"][k]["windows"]
        selected.extend(r["id"] for r in rows)
    assert len(set(selected))==len(selected)==66 and set(split["reserve_ids"])==set(trusted)-set(selected)
    collected=Counter()
    for r in audit:
        collected.update(r["mask"]["counts"])
    assert dict(collected)==dataset["counts"]
    modes=("full","noise","zero","none")
    plans={}
    for mode in modes:
        pre=read(root/mode/"preflight.json")
        plans[mode]=(pre["epoch_plan"],pre["relative_label_sha256"],pre["protocol"]["indices"])
        assert pre["verified"] and len(pre["epoch_plan"])==50 and pre["protocol"]["observation_mode"]==mode
        assert pre["protocol"]["budget"]["updates"]==16050
        smoke=read(root/mode/"smoke.json")
        assert smoke["passed"] and smoke["ema_reload"] and smoke["protocol"]==pre["protocol"]
        assert smoke["prior_max_change"]==0 and (smoke["feedback_max_change"]==0)==(mode=="none")
        report=smoke["observation_augmentation"]
        assert report["mode"]==mode
        if mode=="noise":
            assert abs(report["largest_noise_deg"]-.6)<.001
        if mode=="zero":
            assert 0<report["zeroed"]<report["samples"]
    assert all(plans[m]==plans["full"] for m in modes)
    return {"source":len(source),"candidates":len(audit),"shared_holdouts":16,"matched_epochs":len(plans["full"][0]),"smoke_passed":list(modes)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    print(json.dumps(verify(p.parse_args().report),ensure_ascii=False))
