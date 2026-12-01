"""Check the installed runtime against archived images and simulated clocks only."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np


def deadline_checks(runner):
    profile = runner.PROFILES[runner.B1_WRIST_GRIP]
    start = 2_000_000_000
    seconds = int(profile["duration"]*runner.NS)
    telemetry = SimpleNamespace(active=True, ready=lambda _: None)
    logs = []
    session = runner.Session(telemetry, None, logs.append, start, b3_tracking=True, profile=profile)
    session.started = start
    session.previous = [0.0]*7
    target = [.01]+[0.0]*6
    phase = dict(phase="ready", reference_status="use_wrist", wrist_xy_mm=[1,1], relative_height_mm=2.)
    message = dict(grasp_alignment=dict(coupled_approach=phase))

    def fails(at, needle, heartbeat=True):
        if heartbeat:
            session.beat = session.predicted = at
        try:
            session.watchdog(at)
        except RuntimeError as exc:
            assert needle in str(exc)
        else:
            raise AssertionError("Expected protected abort")

    session.wrist_handoff_deadline(message, target, start+seconds-100_000_000)
    assert session.handoff_deadline_ns is None
    fails(start+seconds, "6.3 秒结束")
    session.wrist_handoff_deadline(dict(grasp_alignment=dict(coupled_approach=dict(phase="wrist_reference"))), target, start+100)
    assert session.reference_moved and session.handoff_deadline_ns is None
    session.wrist_handoff_deadline(message,target,start+seconds-80_000_000)
    one = session.handoff_deadline_ns
    session.wrist_handoff_deadline(message,target,one-80_000_000)
    assert one == session.handoff_deadline_ns and len(logs)==1 and one<=start+2*seconds
    session.beat=session.predicted=one-100
    session.watchdog(one-100)
    fails(one,"秒结束")
    fails(one+500_000_000,"心跳或预测超时",heartbeat=False)
    return dict(initial_deadline_s=seconds/1e9, absolute_cap_s=2*seconds/1e9, single_wrist_allowance=True,
                no_allowance_without_sent_view_move=True, heartbeat_stays_active=True)


def check(work, station, name):
    sys.path.insert(0,str(station))
    import runner
    from b1_coupled_approach import tcp
    from b1_coupled_live import CoupledPredictor

    logs=work/"policy_runs"
    data=(logs/(name+".jsonl")).read_bytes()
    rows=[json.loads(line) for line in data.splitlines()]
    header=rows[0]
    observed=[r for r in rows if "sent" in r]
    [path]=[work/k for k,v in header["policy"]["alignment"]["files"].items()
            if k.endswith("/fit_gripper.py") and hashlib.sha256((work/k).read_bytes()).hexdigest()==v]
    spec=importlib.util.spec_from_file_location("station_verified_fk",path)
    kin=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kin)
    matrix=kin.flange(np.degrees(observed[0]["q"][:6]))
    tool=matrix[:3,:3].T@(observed[0]["tip_xyz_mm"]-matrix[:3,3])
    q=observed[0]["q"]
    previous=q
    last=0

    def predict(pixels, query, timestamp):
        model.trace={}
        model.visual=dict(query["visual"],stamp=timestamp)
        return query["prediction"]

    model=SimpleNamespace(history=range(8),aligner=SimpleNamespace(flange=kin.flange,par={"tip":tool}),
                          predict_recorded=predict,last_result=None,chunk=None)
    workers=SimpleNamespace(submit=lambda *_: SimpleNamespace(result=lambda: None))
    adapter=CoupledPredictor(model,header["policy"]["sha256"],header["b1_coupled_approach"]["calibration_sha256"],workers)
    folder=logs/header["capture_dir"]
    first=None
    for index,row in enumerate(observed[:63]):
        image=cv2.imread(str(folder/row["images"]["model"]))
        pixels=np.stack([image[:,:640,::-1],image[:,640:,::-1]])
        stamp=row["stamp"]
        q=row["q"]
        query=dict(q=q, execution=1, previous_sent=previous, previous_stamp=last, gripper_phase="approach",
                   visual=row["grasp_alignment"],prediction=row["p"])
        result=adapter.predict_recorded(pixels,query,stamp)
        item=model.visual["coupled_approach"]
        if item["phase"]=="wrist_reference":
            first=index
            assert not model.visual["aligned"] and item["reference_status"]=="wrist_reference"
            assert np.max(abs(model.last_result-result)) < 1e-7
            assert tcp(result,kin.flange,tool)[0][2] > adapter.reference.floor
            break
        previous,last=row["sent"],stamp
    assert first is not None and 44 <= first <= 56
    return dict(archive_sha256=hashlib.sha256(data).hexdigest(),first_wrist_reference_index=first,
                reference_is_never_close_ready=True,deadlines=deadline_checks(runner))


if __name__ == "__main__":
    work, station, run = sys.argv[1:]
    cv2.setNumThreads(1)
    print(json.dumps(check(Path(work),Path(station),run),sort_keys=True))
