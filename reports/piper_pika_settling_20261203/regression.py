"""Compare direction guards on recorded feedback. No hardware I/O."""
import argparse
import bisect
import hashlib
import json
import struct
import sys
from pathlib import Path

from strict_transport import Boundary, width
from settling import ReverseGuard
HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"piper_b1_pika_root_cause_audit_20261202"))
from audit import packets, MOTOR, DECODER
from replacement_audit import read_motor


def manual(p):
    d=json.loads(p.read_bytes())
    g=d["goals"][-1]
    t=g["request_ns"]
    return g["start_mm"],g["target_mm"],[( (v["rx_ns"]-t)/1e6,json.loads(v["usb_frame"]))
              for v in d["last_motion_frames"] if t<=v["rx_ns"]<d["disable_requested_ns"]]


def replacement(directory):
    events=[json.loads(line) for line in (directory/"trace.jsonl").read_bytes().splitlines()]
    feedback=[e for e in events if e["kind"]=="rx"]
    raw_frames=read_motor((directory/"raw.bin").read_bytes())
    assert len(raw_frames)==len(feedback)
    for a,b in zip(raw_frames,feedback):
        assert all(abs(b[k]-a[k])<1e-7 for k in a)
    cmd=[e for e in events if e["kind"]=="write_return" and e["op"]=="position"][-1]
    off=next(e for e in events if e["kind"]=="write_return" and e["op"]=="disable")
    out=[]
    for e in feedback:
        if cmd["t"]<=e["t"]<off["t"]:
            lo,hi=0.,1.67
            for _ in range(45):
                mid=(lo+hi)*.5
                if width(mid)<e["width"]:lo=mid
                else:hi=mid
            out.append(((e["t"]-cmd["t"])*1000,dict(motor=dict(Position=(lo+hi)*.5,Speed=e["speed"],
                           Current=e["current"]),motorstatus=dict(Status=f'0x{e["status"]:02x}',Voltage=e["voltage"]))))
    return cmd["base"],cmd["target"],out


def settling_capture(p):
    writes=[];buf=bytearray();ends=[];times=[]
    for t,v in packets(p):
        if v[8:11]==b"C\x03\x82" and len(v)>64:
            buf.extend(v[64:]);ends.append(len(buf));times.append(t)
        elif v[8:11]==b"S\x03\x02":
            writes.append((t,v[64:]))
    start,cmd=next((t,b) for t,b in reversed(writes) if b[0]==23)
    off=next(t for t,b in writes if t>start and b[0]==10)
    text=buf.decode("ascii",errors="replace")
    data=[]
    for m in MOTOR.finditer(buf):
        try:
            v,end=DECODER.raw_decode(text,m.start())
            if v["motor"]["Position"] is not None and "Status" in v["motorstatus"]:
                data.append((times[bisect.bisect_left(ends,end)],v))
        except (ValueError,KeyError):pass
    prev=next(v for t,v in reversed(data) if t<start)
    return width(prev["motor"]["Position"]),width(struct.unpack("<f",cmd[1:5])[0]),[
        ((t-start)/1e6,v) for t,v in data if start<=t<off]


def compare(data):
    start,goal,rows=data
    direction=1 if goal>start else -1
    results={}
    for version in ("original","two_outside","selected"):
        now=[0.]
        fault=[]; streak=0;best=start;latched=abs(start-goal)<=1
        gate=Boundary(lambda b:fault.append(b[0]),lambda *args,**kwargs:None,lambda:now[0])
        # Test recorded motor response, including a historical 15 mm target
        # outside today's command allowlist. No command or USB port is opened.
        gate.enabled=True;gate.start=start;gate.goal=goal;gate.mm=start;gate.last_good=0.
        gate.status="0x40";gate.ready=True;gate.last_speed=0.
        for ms,v in rows:
            now[0]=ms/1000
            mm=width(v["motor"]["Position"]);speed=v["motor"]["Speed"];reason=None
            if version=="selected":
                gate.accept(v)
                reason=gate.fault
            else:
                latched |= abs(mm-goal)<=1
                best=(max if direction>0 else min)(best,mm)
                streak=streak+1 if -direction*speed>.35 else 0
                if abs(speed)>2:reason="speed exceeded 2 rad/s"
                elif direction*(mm-goal)>.9:reason="0.9 mm overshoot"
                elif version=="original" and (direction*(mm-start)<-.5 or -direction*speed>.2):reason="reverse response"
                elif version=="two_outside" and abs(mm-goal)>1 and (streak>=2 or direction*(mm-best)<-1):reason="two frames or reverse travel"
                elif version=="two_outside" and latched and mm>goal+2:reason="outward envelope"
            if reason:
                results[version]=dict(ms=round(ms,3),width_mm=round(mm,4),speed_rad_s=speed,reason=reason)
                break
        else:results[version]=None
    results.update(start_mm=round(start,4),target_mm=round(goal,4),frames_before_historical_disable=len(rows))
    return results


if __name__=="__main__":
    a=argparse.ArgumentParser(__doc__)
    a.add_argument("small",type=Path);a.add_argument("manual_dir",type=Path);a.add_argument("replacement",type=Path)
    args=a.parse_args()
    m1=args.manual_dir/"sdk-1795771313479386767.json";m2=args.manual_dir/"sdk-1795782406700225426.json"
    result=dict(settling=compare(settling_capture(args.small)),close15=compare(manual(m1)),
                close40=compare(manual(m2)),open60=compare(replacement(args.replacement)))
    assert result["settling"]["original"] and result["settling"]["selected"] is None
    for case in ("close15","close40","open60"):
        assert result[case]["selected"]["ms"]==result[case]["original"]["ms"]
    for first in (1,-1):
        start,goal=59-first,59
        guard=ReverseGuard()
        assert not guard.trips(start,goal,goal,goal+.05,-.21*first)
        assert guard.trips(start,goal,goal+.05,goal+.06,-.21*first)
        assert ReverseGuard().trips(start,goal,goal+3,goal+3,-.21*first)
        assert ReverseGuard().trips(start,goal,goal,goal,-.36*first)
        assert ReverseGuard().trips(start,goal,goal,goal,-.21*first,complete=False)
    result["sha256"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                      (args.small,m1,m2,args.replacement/"raw.bin",args.replacement/"trace.jsonl")}
    print(json.dumps(result,indent=2))
