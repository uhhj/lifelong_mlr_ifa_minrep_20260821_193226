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
    process=subprocess.Popen([sdk,"-B",str(station/"runner.py"),"guard-preview",str(b.fileno()),key],
                             pass_fds=(b.fileno(),),stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
    b.close()
    rows=[]
    directory=None
    logged=None
    try:
        a.settimeout(.3)
        end=time.monotonic()+36
        beat=time.monotonic()
        while time.monotonic()<end:
            if time.monotonic()>=beat:
                a.sendall(b'{"op":"beat"}')
                beat=time.monotonic()+.25
            try:
                packet=a.recv(65536)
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
            if (row.get("done") or row.get("error") or sum(r.get("pred") is not None for r in rows)>=56
                    or sum("等待同期" in r.get("text","") for r in rows)>=16):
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
    assert events[0]["policy"]==json.loads((station/'profiles.json').read_bytes())[key]
    assert events[0]["policy"]["obs55_reacquire"] and events[0]["policy"]["task"]=="I2"
    assert events[0]["gripper_control"]['open_mm']==55 and events[0]["gripper_control"]['close_mm']==5
    assert events[0]['gripper_control']['cube_mm']==30
    assert directory and (directory/"preview.jpg").is_file()
    assert not any(e.get("sent") or e.get("pika_write_sent") or e.get("active") for e in events)
    path = directory/"inputs.jsonl"
    inputs = [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []
    assert all(r['mode_at_query']=='preview' for r in inputs)
    full = [r for r in inputs if r['plan']['ready']]
    assert events[0]["policy"]["duration"]==30 and events[0]["policy"]["wrist_approach"]
    wrist_plans=[r for r in full if r['plan']['recomputed'] and r['plan']['policy_stage']=='M7']
    assert all('wrist_delta_mm' in r['plan'] for r in wrist_plans)
    delays = []
    histories = []
    for r in full:
        plan=r['plan']
        assert len(r['window'])==8 and len(plan['prior_close_features'])==4
        assert r['p'][6]==(5 if plan['jaw_intent'] in ('CLOSE','HOLD') else 55)
        assert plan['policy_stage']=='M7' and len(plan['phase_weights'])==8
        assert len(plan['cube_phase'])==9 and len(plan['close_score'])==8
        assert len(plan["release_mix"])==8 and len(plan["m3_closed"])==8 and len(plan["handle_scores"])==3
        assert 0<=plan['post_weight']<=1.000001 and 0<=plan['contact_score']<=1
        assert 0<=plan['m5_weight']<=1.00001 and len(plan['m5_start'])==5
        assert len(plan['m5_rod'])==2
        assert 0<=plan['m6_stage']<9 and len(plan['m6_affine'])==4
        delays.append((r['predicted_ns']-r['stamp'])/1e6)
        histories.append(plan['prior_steps'])
    import statistics
    delays.sort()
    counts={}
    for name in ['external','wrist']:
        f=directory/('camera_timing_'+name+'.jsonl')
        if f.exists():counts[name]=len(f.read_bytes().splitlines())
    return dict(goal_mm=sorted(set(r['plan']['m7_goal_mm']for r in full)),reset_count=sum(r['plan']['solve_reason']=='window_changed' for r in full),max_ms=round(max(delays),2) if delays else None,ready_samples=sum(v.get('ready') is True for v in rows),camera_log_rows=counts,wrist_blocks=len(wrist_plans),stages={s:sum(r["plan"]["policy_stage"]==s for r in full) for s in ("M7",)},
                m7_replan_p95_ms=round(sorted((r['predicted_ns']-r['stamp'])/1e6 for r in wrist_plans)[int((len(wrist_plans)-1)*.95)],2) if wrist_plans else None,by_width={k:sum(r["p"][6]==k for r in full) for k in (5,55)},profile=key,verified_windows=len(full),replans=sum(r['plan']['recomputed'] for r in full),
                missing_state_windows=sum(bool(r['plan']['missing_state_indices']) for r in full),
                max_past_steps=max(histories,default=0),exec_events=0,
                median_ms=round(statistics.median(delays),2) if delays else None,
                p95_ms=round(delays[int((len(delays)-1)*.95)],2) if delays else None,preview_image=True,status=status,
                live_prediction=any(r.get("pred") is not None for r in rows),rx=packets("rx")-rx,tx=packets("tx")-tx,
                transport=events[0]["gripper_transport"],full_predictions=sum(x.get("full",False) and x.get("event")=="prediction" for x in events),
                usb_position_writes=sum(bool(x.get("pika_write_sent")) for x in events),
                binary=events[0]["gripper_control"],closed_as_preview=True,log=logged.name)


if __name__=="__main__":
    station,work=map(Path,sys.argv[1:3])
    result=probe(station,"I2-Drawer-J35-E03-M7-5-30-20261217")
    (work/sys.argv[3]).write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(result,ensure_ascii=False),flush=True)
