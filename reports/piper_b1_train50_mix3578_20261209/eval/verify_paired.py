"""Verify the two locked model replays and construct paired comparisons by episode and by event."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_bytes())


def rows(report):
    return {r["reverse_rank"]: r for r in report["episodes"]}


def paired(old, new):
    assert set(old) == set(new)
    keys = [k for k in old if old[k] is not None and new[k] is not None]
    return dict(all=len(old), scored=len(keys), old_only=sum(old[k] and not new[k] for k in keys),
                new_only=sum(new[k] and not old[k] for k in keys), both=sum(old[k] and new[k] for k in keys),
                neither=sum(not(old[k] or new[k]) for k in keys))


def per_event(records):
    return {(rank, ev["peak"]): ev["comparable"][0] for rank, r in records.items()
            for ev in r["recovery"] if ev["comparable"]}


def verify(root):
    old, new = [read(root / (tag + ".json")) for tag in ("d25", "mix")]
    old_roll, new_roll = [read(root / (tag + "_recursive.json")) for tag in ("d25", "mix")]
    assert old["selection"]["weight"] == "1c23856e43d81f397027d5ffbd98da26eb33c95f31db0413a96ea8f0d494513c"
    assert old["selection"]["weight"] != new["selection"]["weight"]
    ref, curr = rows(old), rows(new)
    assert set(ref) == set(curr) == {103, 66, 59, 42, 34, 29, 21, 16}
    assert all(ref[r]["test_input_sha256"] == curr[r]["test_input_sha256"] for r in ref)
    for run, roll in zip((old,new),(old_roll,new_roll)):
        rec, rec_roll = rows(run), rows(roll)
        assert run["selection"] == roll["selection"]
        assert set(rec) == set(rec_roll)
        for r, value in rec.items():
            geometry = value["pose_at_close"]
            phase = value["timing"]["phases"]["close"]
            if geometry:
                for t in (5,10,15):
                    assert value["pose_time_hits"][str(t)] == (geometry["distance_mm"] <= t and phase["abs_within_eight"])
            for span,v in rec_roll[r]["blocks"].items():
                assert v["expert_oracle_max_abs"] < 1e-7
                if span == "1":
                    assert abs(v["distance_mm"] - geometry["distance_mm"]) < .4
        for t in ("5","10","15"):
            assert run["summary"]["grasp_pose_time_hits"][t] == sum(v["pose_time_hits"][t] is True for v in rec.values())
        events=per_event(rec)
        assert len(events) == run["summary"]["correction_events"] == 5
        for t in ("0","1","2"):
            assert run["summary"]["first_recovery_radial_hits"][t] == sum(v["gain_above_mm"][t] for v in events.values())
        for span,info in roll["summaries"].items():
            measured = [r["blocks"][span] for r in rec_roll.values() if span in r["blocks"]]
            assert info["scored"] == len(measured)
            if measured:
                assert abs(info["median_mm"] - median(v["distance_mm"] for v in measured)) < .0002
            for t in ("5","10","15"):
                assert info["hits"][t] == sum(v["hit"][t] for v in measured)
    old_events,new_events = per_event(ref),per_event(curr)
    for k in old_events:
        assert old_events[k]["row"] == new_events[k]["row"]
    result = {"test_episodes":len(ref), "matched_recovery_events":len(old_events), "paired_correction":{},
              "paired_closure":{}, "paired_recursive":{}}
    for t in ("0","1","2"):
        result["paired_correction"][t]=paired(*[{k:v["gain_above_mm"][t] for k,v in source.items()} for source in (old_events,new_events)])
    for t in ("5","10","15"):
        result["paired_closure"][t]=paired(*[{k:v["pose_time_hits"][t] for k,v in source.items()} for source in (ref,curr)])
    result["paired_pose_carry_release"]=paired(*[{k:v["combined"] for k,v in source.items()} for source in (ref,curr)])
    for span in ("1","2","4"):
        result["paired_recursive"][span]={}
        for t in ("5","10","15"):
            result["paired_recursive"][span][t]=paired(*[
                {r:v["blocks"][span]["hit"][t] if span in v["blocks"] else None for r,v in rows(x).items()}
                for x in (old_roll,new_roll)])
    result["stratified"] = {}
    for group in sorted({v["group"] for v in ref.values()}):
        ids = {k for k, r in ref.items() if r["group"] == group}
        subset_events = [key for key in old_events if key[0] in ids]
        info = {
            "episodes": len(ids),
            "grasp_pose_time_10mm": paired(*[
                {k: source[k]["pose_time_hits"]["10"] for k in ids} for source in (ref,curr)]),
            "first_recovery_radial_gt1mm": paired(*[
                {k: source[k]["gain_above_mm"]["1"] for k in subset_events} for source in (old_events,new_events)]),
            "scope": "groups from the fixed test split",
        }
        result["stratified"][group] = info
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args=parser.parse_args()
    print(json.dumps(verify(args.directory),indent=2))
