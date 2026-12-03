"""Align archived gripper motion, reported voltage and independent CAN coverage."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct
import sys

PRIOR = Path(__file__).resolve().parents[1] / "piper_b1_pika_root_cause_audit_20261202"
sys.path.insert(0, str(PRIOR))
from audit import brief
from replacement_audit import read_motor

CAN = struct.Struct("<QQIBBH8s")
TZ = timezone(timedelta(hours=8))


def clock(ns):
    return datetime.fromtimestamp(ns/1e9, TZ).isoformat(timespec="milliseconds")


def span(values):
    finite = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return [round(min(finite), 4), round(max(finite), 4)] if finite else None


def signal(rows, start, end):
    window = sorted((r for r in rows if start <= r[0] <= end), key=lambda r: r[0])
    times = sorted({r[0] for r in window})
    return dict(frames=len(window), first_ms_from_end=round((times[0]-end)/1e6, 3) if times else None,
                last_ms_from_end=round((times[-1]-end)/1e6, 3) if times else None,
                max_between_receipts_ms=round(max((b-a for a,b in zip(times,times[1:])),default=0)/1e6,3) if len(times)>1 else None,
                voltage_v=span([r[5] for r in window]), width_mm=span([r[1] for r in window]),
                status=dict(sorted(Counter(str(r[6]) for r in window).items())))


def can_voltages(work, event_times):
    out = {key:[] for key in event_times}
    captures = sorted((work.parent / "diagnostics").glob("piper_passive_*/frames-*.bin"))
    for path in captures:
        n = path.stat().st_size // CAN.size
        if not n:
            continue
        with path.open("rb") as handle, mmap.mmap(handle.fileno(),0,access=mmap.ACCESS_READ) as data:
            def at(i):
                return struct.unpack_from("<Q", data, i * CAN.size + 8)[0]
            first,last = at(0),at(n-1)
            for key,t in event_times.items():
                start,end = t-250_000_000,t+250_000_000
                if first>end or last<start:
                    continue
                a=bisect_left(range(n),start,key=at)
                b=bisect_right(range(n),end,key=at)
                for i in range(a,b):
                    _,_,cid,_,dlc,flags,body=CAN.unpack_from(data,i*CAN.size)
                    if 0x261<=cid<=0x266 and dlc==8 and not flags & (4|8|32):
                        out[key].append((cid, int.from_bytes(body[:2],"big")/10))
    return {k:dict(frames=len(rows),axes=len({cid for cid,_ in rows}),voltage_v=span([v for _,v in rows])) for k,rows in out.items()}


def controller_heartbeat(work, event_times):
    # A controller heartbeat is independent of Pika's USB parser but carries no rail voltage.
    result={k:{} for k in event_times}
    directory=work.parent/"diagnostics"/"pika_usb_evidence"
    for path in sorted(directory.glob("pair_*/can.log")):
        wall,mono=map(int,(path.parent/"timeline.txt").read_text().split()[:2])
        with path.open("rb") as capture:
            for line in capture:
                if b" 2A1#" not in line:
                    continue
                stamp,_,msg=line.strip().split()
                sec,micro=stamp[1:-1].split(b".")
                t=int(sec)*10**9+int(micro.ljust(9,b"0"))-wall+mono
                for key,end in event_times.items():
                    if end-75_000_000<=t<=end:
                        result[key][t]=msg.split(b"#")[1].decode()
    evidence={}
    for key,buffer in result.items():
        times=sorted(buffer)
        evidence[key]=dict(frames=len(times),max_gap_ms=round(max((b-a for a,b in zip(times,times[1:])),default=0)/1e6,3) if len(times)>1 else None,
                           distinct_status_byte=[f"0x{x:02x}" for x in sorted({int(body[2:4],16) for body in buffer.values()})])
    return evidence


def original(work):
    folder=work/"policy_runs"
    header=json.loads(next(folder.glob("20261127_202905*.jsonl")).open("rb").readline())
    off=header["wall_ns"]-header["mono_ns"]
    manuals=sorted((folder/"manual_gripper").glob("sdk-*.json"))
    alarms=[]
    times={}
    for source in manuals:
        d=json.loads(source.read_bytes())
        if "电压" not in d["result"]:
            continue
        t=d["fault_or_stop_ns"]
        rows=d["recent_feedback"]
        low=[r for r in rows if r[2]<17]
        assert low
        last=d["goals"][-1]
        ns=lambda r:round(r[0]*1e9)
        motion_rows=d.get("last_motion_frames",[])+d.get("last_completed_motion",{}).get("frames",[])
        raw_near=[r for r in motion_rows if r.get("usb_frame") and abs(r["rx_ns"]-t)<=150_000_000]
        local=clock(t+off)
        times[local]=t
        alarms.append(dict(time=local, report_file=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            low_observations=len(low),low_v_status_counts=dict(Counter(f"{r[2]} / {r[3]}" for r in low)),
            low_span_ms=round((ns(low[-1])-ns(low[0]))/1e6,3), width_during_low_mm=span([r[1] for r in low]),
            invalid_width_during_low=sum(not math.isfinite(r[1]) for r in low),
            previous_v=next((r[2] for r in reversed(rows) if ns(r)<ns(low[0])),None),
            next_v=next((r[2] for r in rows if ns(r)>ns(low[-1])),None),
            last_goal_age_s=round((t-last["request_ns"])/1e9,3),
            last_goal_observed_mm=last.get("observed_mm"), last_goal_mm=last["target_mm"],
            retained_raw_at_low=sum(any(abs(r["rx_ns"]-ns(x))<=1000 for x in low) for r in raw_near),
            raw_status_source=d.get("feedback_source")))
    events=[]
    prior=json.loads((PRIOR/"evidence.json").read_bytes())
    for ref in prior["stop_excerpts"]:
        if not ref.get("opening_signature"):
            continue
        path=folder/(ref["run"]+".jsonl")
        with path.open("rb") as f:
            head=json.loads(f.readline())
            items=[json.loads(line) for line in f if b'"pika_stop_trace"' in line]
        d=next(r for r in items if r["event"]=="pika_stop_trace")
        t=d["stop_requested_ns"]
        rows=[brief(f) for f in d["frames"] if f.get("usb_frame")]
        when=t+head["wall_ns"]-head["mono_ns"]
        key=clock(when);times[key]=t
        events.append(dict(time=key,run=ref["run"],prior_250ms=signal(rows,t-250_000_000,t),
                           prior_75ms=signal(rows,t-75_000_000,t)))
    identity="sdk-1795782406700225426.json"
    manual=json.loads((folder/"manual_gripper"/identity).read_bytes())
    t=manual["disable_requested_ns"]
    rows=[brief(f) for f in manual["last_motion_frames"]]
    key=clock(t+off); times[key]=t
    events.append(dict(time=key,run="manual_40_mm_reverse",prior_250ms=signal(rows,t-250_000_000,t),
                       prior_75ms=signal(rows,t-75_000_000,t)))
    can=can_voltages(work,times)
    heartbeat=controller_heartbeat(work,times)
    for group in [alarms,events]:
        for r in group:
            r["independent_arm_voltage_window"]=can[r["time"]]
            r["arm_controller_heartbeat_prior_75ms"]=heartbeat[r["time"]]
    return dict(manual_reports=len(manuals),manual_voltage_alarms=alarms,original_opening_windows=events)


def replacement(folder):
    events=[json.loads(l) for l in (folder/"trace.jsonl").read_bytes().splitlines()]
    rx=[r for r in events if r["kind"]=="rx"]
    wire=read_motor((folder/"raw.bin").read_bytes())
    assert len(rx)==len(wire)
    for row,w in zip(rx,wire):
        assert all(math.isclose(row[k],v,abs_tol=1e-7) for k,v in w.items())
    inputs=[r for r in events if r["kind"]=="write_return"]
    goals=[r for r in inputs if r["op"]=="position"]
    first,second=goals
    stop=next(r for r in inputs if r["op"]=="disable")
    rows=[(round(r["t"]*1e9),r["width"],r["current"],r["speed"],None,r["voltage"],r["status"]) for r in rx]
    first_t,second_t,end=[round(r["t"]*1e9) for r in (first,second,stop)]
    return dict(raw_frames=len(wire), host_operations=[r["op"] for r in inputs],
                write_interval_ms=round((second_t-first_t)/1e6,3),
                first_move=signal(rows,first_t,second_t-1),second_move_before_disable=signal(rows,second_t,end),
                second_move_to_rest_200ms=signal(rows,second_t,second_t+200_000_000))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archives",type=Path)
    p.add_argument("source",choices=("original","replacement"))
    args=p.parse_args()
    result=original(args.archives) if args.source=="original" else replacement(args.archives)
    print(json.dumps(result,indent=2,sort_keys=True,allow_nan=False))
