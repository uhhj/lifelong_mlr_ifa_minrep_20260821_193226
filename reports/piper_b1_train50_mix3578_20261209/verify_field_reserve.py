"""Cross-check both independent offline subsets and summarize paired outcomes."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def summary(rows):
    result = {}
    for key in ("5", "10", "15"):
        values = [r["hits"][key] for r in rows]
        result[key + "_mm"] = {"hit": values.count(True), "miss": values.count(False), "unknown": values.count(None)}
    values = [r["pose_error_mm"] for r in rows if r["pose_error_mm"] is not None]
    result["median_pose_error_mm"] = round(median(values),4) if values else None
    count = Counter(r["composite"] for r in rows)
    result["pose_carry_release"] = {"hit":count[True],"miss":count[False],"unknown":count[None]}
    return result


def audit(root):
    labels = ("baseline", "new")
    runs = [read(root/"reserve"/(label+".json")) for label in labels]
    fields = [read(root/"field"/(label+".json")) for label in labels]
    official = [read(root/"eval"/name) for name in ("d25.json","mix.json")]
    reports = {}
    for label, data, field, heldout in zip(labels,runs,fields,official):
        assert data["weight"] == field["weight"] == heldout["selection"]["weight"]
        control = data["positive_control"]
        reference = next(r for r in heldout["episodes"] if r["reverse_rank"]==control["rank"])
        assert control["timing"]==reference["timing"] and control["hits"]==reference["pose_time_hits"]
        assert abs(control["pose_error_mm"]-reference["pose_at_close"]["distance_mm"]) < 0.001
        rows = data["common_reserve"]
        assert len({r["rank"] for r in rows})==10
        groups = sorted({r["group"] for r in rows})
        reports[label] = {
            "all": summary(rows),
            "groups": {g: summary([r for r in rows if r["group"]==g]) for g in groups},
            "epoch":data["epoch"],
        }
    old, new = [{r["rank"]:r for r in run["common_reserve"]} for run in runs]
    assert old.keys()==new.keys()
    for k in old:
        assert old[k]["input_sha256"]==new[k]["input_sha256"]
    assert [r["sent_steps"] for r in fields[0]["records"]]==[106,45,94,168]
    assert [r["recorded_vs_replay_max_width_diff_mm"] for r in fields[0]["records"]]==[0]*4
    for a,b in zip(fields[0]["records"],fields[1]["records"]):
        for k in ("session_window","inputs_sha256","execution_sha256","sent_steps","blocks","detectable_offset_blocks"):
            assert a[k]==b[k]
    reports["paired_10mm"] = [
        {"rank":k,"group":old[k]["group"],"old":old[k]["hits"]["10"],"new":new[k]["hits"]["10"]}
        for k in sorted(old)
    ]
    return reports


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    print(json.dumps(audit(parser.parse_args().root),ensure_ascii=False,indent=2))
