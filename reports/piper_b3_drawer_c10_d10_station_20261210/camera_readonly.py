"""Use both real camera feeds with frozen recorded feedback in the inference worker only."""
import fcntl
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import cv2
import numpy as np


def preview(station, work, run, key):
    profiles=json.loads((station/"profiles.json").read_bytes())
    profile=profiles[key]
    sys.path[:0]=[str(station),str(station.parents[1]/"synchronized_capture")]
    from runner import inference_environment
    from cameras import configured_cameras
    nodes=[c["device"] for c in configured_cameras().values()]
    if subprocess.run(["fuser",*nodes],capture_output=True).returncode!=1:
        raise RuntimeError("A camera is currently in use")
    cache=run/"cache"
    meta=json.loads((cache/"metadata.json").read_bytes())
    state=np.load(cache/"state.npy",mmap_mode="r")
    first=next(e["start"] for e in meta["episodes"] if e["split"]=="train")
    q=state[first].tolist()
    with (station.parents[1]/"synchronized_capture/recorder.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        directory=work/("camera_"+profile["group"]+str(time.time_ns()))
        a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
        env=inference_environment(key)
        with (work/(key+".camera.log")).open("ab") as log:
            proc=subprocess.Popen([sys.executable,"-B",str(station/"runner.py"),"infer",str(b.fileno()),key,"--capture-dir",str(directory)],
                                  pass_fds=(b.fileno(),),stdout=log,stderr=subprocess.STDOUT,env=env)
        b.close()
        a.settimeout(16)
        queries=0
        predictions=0
        seen_query=False
        try:
            packet=json.loads(a.recv(8192))
            assert packet["op"]=="cameras",packet
            a.sendall(b'{"op":"prepare"}')
            deadline=time.monotonic()+13
            while time.monotonic()<deadline and predictions<12:
                row=json.loads(a.recv(8192))
                assert row["op"] in ("query","predict"),row
                if row["op"]=="query":
                    queries+=1
                    seen_query=True
                    a.sendall(json.dumps(dict(q=q,mode_at_query="preview",execution=0,
                        previous_stamp=None,previous_sent=None,feedback_ns={"source":"recorded_diagnostic_fixture"})).encode())
                elif row["full"]:
                    assert seen_query and len(row["p"])==7 and all(map(math.isfinite,row["p"]))
                    predictions+=1
            assert predictions>=12
        finally:
            a.close()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(7)
        image=cv2.imread(str(directory/"preview.jpg"))
        assert image is not None and image.shape[:2]==(240,640)
        evidence=[json.loads(l) for l in (directory/"inputs.jsonl").read_bytes().splitlines()]
        assert all(r["mode_at_query"]=="preview" for r in evidence)
        assert sum(r["plan"]["ready"] and len(r["window"])==8 for r in evidence)>=predictions
        cameras={}
        for role in ("external","wrist"):
            data=[json.loads(l) for l in (directory/f"camera_timing_{role}.jsonl").read_bytes().splitlines()]
            frames=[r for r in data if r["kind"]=="frame"]
            cameras[role]=dict(frames=len(frames),hardware_counter_matches=sum(r["metadata_status"]=="ok" for r in frames))
        return dict(key=key,camera_sample_count=cameras,queries=queries,full_windows=predictions,preview_shape=list(image.shape),
                   feedback="archived fixture",execution_process_started=False,
                   inference_environment_drops_system_packages="/usr/lib/python3/dist-packages" not in env.get("PYTHONPATH","").split(os.pathsep))


if __name__=="__main__":
    root,work,run=map(Path,sys.argv[1:4])
    for group in ("D","C"):
        print(json.dumps(preview(root,work,run,f"B3-Drawer-{group}10-20261210"),ensure_ascii=False),flush=True)
