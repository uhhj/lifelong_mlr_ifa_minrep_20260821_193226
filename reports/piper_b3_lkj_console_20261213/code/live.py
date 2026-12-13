"""Read-only probe of the actual desktop's guard-preview process. Never request execution."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


def packets(name):
    return int(Path(f"/sys/class/net/can0/statistics/{name}_packets").read_text())


def probe(station,key):
    sdk=(station/"sdk_python").read_text().strip()
    a,b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    tx,rx=packets("tx"),packets("rx")
    process=subprocess.Popen([sdk,"-B",str(station/"runner.py"),"guard-preview",str(b.fileno()),key,sdk],
                             pass_fds=(b.fileno(),),stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    b.close()
    rows=[]
    directory=None
    logged=None
    try:
        a.settimeout(.3)
        end=time.monotonic()+22
        beat=time.monotonic()
        while time.monotonic()<end:
            if time.monotonic()>=beat:
                a.sendall(b'{"op":"beat"}')
                beat=time.monotonic()+.25
            try:
                packet=a.recv(8192)
            except socket.timeout:
                continue
            if not packet:
                break
            row=json.loads(packet)
            rows.append(row)
            assert not row.get("active")
            if "capture_dir" in row:
                directory=station.parent/"policy_runs"/row["capture_dir"]
            if "log" in row:
                logged=station.parent/"policy_runs"/row["log"]
            if (row.get("done") or row.get("error") or sum(r.get("pred") is not None for r in rows)>=5
                    or sum("等待同期" in r.get("text","") for r in rows)>=3):
                break
        if process.poll() is None:
            try:
                a.sendall(b'{"op":"close"}')
            except BrokenPipeError:
                pass
            process.wait(12)
    finally:
        a.close()
        if process.poll() is None:
            process.terminate()
            process.wait(8)
    status=[r.get("error") or r.get("text") for r in rows if r.get("error") or r.get("text")][-4:]
    assert logged and logged.exists(), (status,process.stderr.read()[-500:])
    events=[json.loads(x) for x in logged.read_bytes().splitlines()]
    assert events[0]["event"]=="preview" and events[-1]["outcome"]=="preview"
    assert not any(e.get("sent_ids") or e["event"] in ("start","start_clicked","target_fault") for e in events)
    assert events[0]["gripper_transport"]["opcode"]=="0x17"
    assert directory and (directory/"preview.jpg").is_file()
    return dict(profile=key,preview_image=True,status=status,
                live_prediction=any(r.get("pred") is not None for r in rows),rx=packets("rx")-rx,tx=packets("tx")-tx,
                transport=events[0]["gripper_transport"],full_predictions=sum(x.get("full",False) and x.get("event")=="prediction" for x in events),
                usb_position_writes=sum(bool(x.get("pika_write_sent")) for x in events),
                binary=events[0]["gripper_control"],closed_as_preview=True,log=logged.name)


if __name__=="__main__":
    station,dest=map(Path,sys.argv[1:3])
    reports=[]
    for entry in json.loads((dest.parent/"setup.json").read_text()).values():
        result=probe(station,entry["key"])
        print(json.dumps(result,ensure_ascii=False),flush=True)
        reports.append(result)
    (dest/"live.json").write_text(json.dumps(reports,ensure_ascii=False,indent=2)+"\n")
