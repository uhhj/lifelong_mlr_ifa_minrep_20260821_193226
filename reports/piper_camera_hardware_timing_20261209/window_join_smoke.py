"""Join real preview windows to diagnostic rows using a camera-only inference fixture."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import socket
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch


def verify(project, station, work):
    sys.path[:0] = [str(station), str(project/"synchronized_capture")]
    import cv2
    import numpy as np
    import runner
    from cameras import configured_cameras

    class PreviewFixture:
        def __init__(self):
            self.history = deque(maxlen=8)
            self.trace = {}
        def prepare_views(self, views):
            return np.stack([cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in views])
        def predict_window(self, pixels, query, stamps, sequences):
            self.history = deque(stamps, maxlen=8)
            return list(query["q"])

    nodes = [row["device"] for row in configured_cameras().values()]
    if subprocess.run(["fuser", *nodes], capture_output=True).returncode != 1:
        raise RuntimeError("RGB device in use or owner check failed")
    with tempfile.TemporaryDirectory(dir=work) as tmp, ThreadPoolExecutor(max_workers=1) as pool,          patch.object(runner, "load_policy", return_value=PreviewFixture()):
        root = Path(tmp)/"preview"
        a,b = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        a.settimeout(16)
        b.settimeout(16)
        done=pool.submit(runner.infer, b, "B1-Train50-D25-20261209", root)
        try:
            assert runner.receive(a)["op"]=="cameras"
            runner.send(a, {"op":"prepare"})
            for _ in range(16):
                msg=runner.receive(a)
                assert msg["op"]=="query"
                runner.send(a, {"q":[0.]*7, "feedback_ns":msg["stamp"], "mode_at_query":"preview",
                                "execution":0})
                assert runner.receive(a)["op"]=="predict"
            # End at a query boundary so the worker can cleanly flush its camera sidecars.
            assert runner.receive(a)["op"]=="query"
        finally:
            a.close()
            try:
                done.result(timeout=12)
            except EOFError:
                pass
            finally:
                b.close()
        windows = [json.loads(line) for line in (root/"inputs.jsonl").read_bytes().splitlines()]
        assert len(windows)==16 and all(w["mode_at_query"]=="preview" for w in windows)
        result={}
        for role in ("external","wrist"):
            side=[json.loads(line) for line in (root/f"camera_timing_{role}.jsonl").read_bytes().splitlines()]
            by_key = {(r["sequence"],r["host_monotonic_ns"]):r for r in side if r["kind"]=="frame"}
            joined=set()
            count=0
            for row in windows:
                for frame in row["window"]:
                    f = frame["cameras"][role]
                    k = f["sequence"],f["host_monotonic_ns"]
                    assert by_key[k]["read_started_monotonic_ns"]==f["read_started_monotonic_ns"]
                    assert by_key[k]["metadata_status"]=="ok"
                    joined.add(k)
                    count+=1
            result[role]=dict(window_entries=count,unique_frames_joined=len(joined),
                             frames_in_sidecar=len(by_key),diagnostic_drops=side[-1]["diagnostic_queue_drops"])
        return dict(windows=len(windows),full_histories=sum(len(r["window"])==8 for r in windows),
                    roles=result,predictor="fixture",state="synthetic",actuator_open=False)


if __name__=="__main__":
    print(json.dumps(verify(*map(Path,sys.argv[1:4]))))
