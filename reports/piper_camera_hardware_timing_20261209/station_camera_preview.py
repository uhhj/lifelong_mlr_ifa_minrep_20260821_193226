"""Run the station's camera-only preview handshake on free RGB devices."""
from collections import Counter
from pathlib import Path
import json
import os
import socket
import statistics
import subprocess
import sys
import time


def summary(rows):
    frames=[row for row in rows if row["kind"]=="frame"]
    good=[r for r in frames if r["metadata_status"]=="ok"]
    assert all(r["read_started_monotonic_ns"]<=r["host_monotonic_ns"] for r in frames)
    assert len({r["v4l2_timestamp_us"] for r in good})==len(good)
    source_keys=[(r["sequence"],r["host_monotonic_ns"]) for r in frames]
    assert len(set(source_keys))==len(source_keys)
    diffs=lambda field:[(b[field]-a[field]) % (1<<32) for a,b in zip(good,good[1:])]
    counter_delta=diffs("device_frame_counter")
    pts_delta=diffs("device_pts_us")
    assert all(v>0 for v in counter_delta) and all(v>0 for v in pts_delta)
    return dict(application_frames=len(frames),hardware_matches=len(good),
        metadata_only=sum(r["kind"]=="metadata_only" for r in rows),
        application_sequence_start=frames[0]["sequence"],application_sequence_end=frames[-1]["sequence"],
        hardware_sequence_steps=dict(Counter(counter_delta)),
        hardware_pts_delta_us_p50=statistics.median(pts_delta),
        v4l2_flags=dict(Counter(r["v4l2_buffer_flags"] for r in good)),
        missing_by_reason=dict(Counter(r["metadata_status"] for r in frames if r["metadata_status"]!="ok")),
        header=rows[0],end=rows[-1])


def preview(work, project, station):
    sys.path.insert(0,str(project/"synchronized_capture"))
    from cameras import configured_cameras
    nodes=[c["device"] for c in configured_cameras().values()]
    used=subprocess.run(["fuser",*nodes],capture_output=True)
    if used.returncode!=1:
        raise RuntimeError("RGB device in use or owner check failed")
    root=work/("preview_"+str(time.time_ns()))
    a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    env=dict(os.environ)
    env.pop("PYTHONPATH",None)
    proc=subprocess.Popen([sys.executable,"-B",str(station/"runner.py"),"infer",str(b.fileno()),
                           "B1-Train50-D25-20261209","--capture-dir",str(root)],
                          pass_fds=(b.fileno(),),stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
    b.close()
    try:
        a.settimeout(12)
        packet=json.loads(a.recv(4096))
        if packet.get("op")!="cameras":
            raise RuntimeError(str(packet))
        shapes= {}
        for _ in range(160):
            time.sleep(.05)
            counts=[p.stat().st_size for p in root.glob("camera_timing_*.jsonl")]
            if len(counts)==2 and all(n>75000 for n in counts):
                break
        a.send(json.dumps({"op":"finish-camera-preview"}).encode())
        _,stderr=proc.communicate(timeout=8)
        if proc.returncode!=0:raise RuntimeError(stderr.decode(errors="replace")[-1600:])
    finally:
        a.close()
        if proc.poll() is None:
            proc.terminate()
            proc.communicate(timeout=5)
    result={role:summary([json.loads(l) for l in (root/f"camera_timing_{role}.jsonl").read_bytes().splitlines()])
            for role in ("external","wrist")}
    assert all(r["application_frames"]>=100 and r["application_frames"]==r["hardware_matches"] and
               r["end"]["diagnostic_queue_drops"]==0 for r in result.values())
    from cv2 import imread
    return dict(camera_preview_message=packet["op"],preview_resolution=list(imread(str(root/"preview.jpg")).shape[:2]),
        name=root.name,model_preparation_requested=False,hardware_control_process_started=False,cameras=result)


if __name__=="__main__":
    print(json.dumps(preview(*map(Path,sys.argv[1:4]))))
