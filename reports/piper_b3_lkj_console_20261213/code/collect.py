"""Check installed files, profiles, and read-only evidence without invoking any device APIs."""
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(station, work):
    from prepare import patch
    previous=read(work/"before/profiles.json")
    profiles=read(station/"profiles.json")
    entries=read(work/"setup.json")
    assert all(profiles[k]==p for k,p in previous.items())
    assert set(profiles)-set(previous)=={v["key"] for v in entries.values()}
    assert patch((work/"before/runner.py").read_text())==(station/"runner.py").read_text()
    assert digest(station/"catalog.py")==digest(work/"before/catalog.py")
    data=work/"warmed"
    assert digest(station/"b3_state5_policy.py")==digest(data/"b3_state5_policy.py")
    files=[station/n for n in ["runner.py","b3_state5_policy.py","i1_policy.py","i1_schedule.py","profiles.json","pika_usb17.py","catalog.py"]]
    mock=read(work/"mock.json")
    fixture=read(data/"fixtures.json")
    field=read(data/"live.json")
    report={}
    for label,spec in entries.items():
        k=spec["key"]
        p=profiles[k]
        assert p["group"]==label[0] and p["epoch"]==int(label[1:]) and p["updates"]==321*p["epoch"]
        assert p["gripper_transport"]=="pika_usb17" and [p["gripper_close_mm"],p["gripper_open_mm"]]==[30,70]
        assert "start_range" not in p and not p.get("gripper_close_below_feedback")
        assert digest(station.parent/p["checkpoint"])==spec["sha256"]==p["sha256"]
        name=f"verified-{k}.json"
        files.append(station/name)
        record=read(station/name)
        assert record==read(data/name)
        assert record["predictor_sha256"]==digest(station/"b3_state5_policy.py")
        assert record["runner_sha256"]==digest(station/"runner.py")
        assert record["profile"]==k and record["sha256"]==p["sha256"]
        cam,=[z for z in fixture if z["key"]==k]
        folder,=data.glob("camera_"+label[0]+"*")
        lines=[json.loads(l) for l in (folder/"inputs.jsonl").read_bytes().splitlines()]
        full=[r for r in lines if r["plan"]["ready"]]
        assert len(full)>=48 and all(r["mode_at_query"]=="preview" for r in lines)
        for r in full:
            plan=r["plan"]
            assert len(r["window"])==len(plan["state_rows"])==8
            assert r["q"]==plan["state_rows"][-1] and not plan["missing_state_indices"]
            assert r["p"][6]==(30 if plan["jaw_intent"] in ("CLOSE","HOLD") else 70)
            for current,prev in zip(r["window"][1:],r["window"]):
                assert 0 < current["stamp"]-prev["stamp"]<=50_000_000
                for view in ("external","wrist"):
                    assert current["cameras"][view]["sequence"]-prev["cameras"][view]["sequence"]==1
        probe,=[z for z in field if z["profile"]==k]
        events=[json.loads(b) for b in (station.parent/"policy_runs"/probe["log"]).read_bytes().splitlines()]
        assert not any(e.get("sent_ids") or e.get("sent") or e.get("pika_write_sent") or
                       e["event"] in ("start","start_clicked") for e in events)
        assert events[-1]["outcome"]=="preview"
        assert events[0]["policy"]==p
        report[label]=dict(model=spec, checks=record, mock=mock[label[0]], camera_fixture=cam,
                           live={a:b for a,b in probe.items() if a!="log"})
    return dict(models=report,prior_count=len(previous),installed_count=len(profiles),
                old_profiles_unchanged=True,files={p.name:digest(p) for p in files},
                original_runner_sha256=digest(work/"before/runner.py"))


if __name__=="__main__":
    print(json.dumps(collect(*map(Path,sys.argv[1:3])), ensure_ascii=False))
