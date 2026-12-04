"""Replay original USB boundaries and recorded drive reports into in-memory writes."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
REPORTS=HERE.parent
sys.path[1:1]=[str(REPORTS/"piper_pika_retry_20261204"),str(REPORTS/"piper_pika_settling_20261203")]
import strict_transport as guard
assert Path(guard.__file__).resolve().parent==HERE
from regression import manual, replacement, compare
from replay import captures, recovery_test
from timing import packets


def run(events, goal_packet, start, good, *, tick_at=None):
    now=[0.]
    writes=[]
    g=guard.Boundary(lambda p:writes.append((now[0],p[0])),lambda *a,**kw:None,lambda:now[0])
    g.enabled=True
    g.start=start
    g.goal=guard.width(struct.unpack_from("<f",goal_packet,1)[0])
    g.mm=guard.width(good["motor"]["Position"])
    g.status="0x40"
    g.ready=True
    g.last_good=0.
    g.last_speed=good["motor"]["Speed"]
    g.retry.begin(goal_packet,start,g.goal,0.)
    first=events[0][0]
    held=[]
    for ns,obj in events:
        now[0]=(ns-first)/1e9+.006
        g.tick()
        accepted=g.accept(obj)
        if not accepted and g.bad_since is not None:
            count=len(writes)
            g.command(goal_packet)
            g.check_retry()
            assert not any(op==23 for _,op in writes[count:])
            held.append((ns-first)/1e6)
        g.flush_position()
        if g.fault:
            break
    if tick_at is not None:
        now[0]=tick_at
        g.tick()
    off=next((round((t-.006)*1000,3) for t,op in writes if op==10),None)
    return dict(fault=g.fault,disable_from_first_ms=off,held_at_ms=held,positions_during_review=0,
                accepted_width_mm=round(g.mm,4),position_write_times_ms=[round((t-.006)*1000,3) for t,op in writes if op==23])


def inspect_capture(path):
    buf=bytearray()
    events=[]
    tx=[]
    for ns,p in packets(path):
        if p[8:11]==b"C\x03\x82" and len(p)>64:
            buf.extend(p[64:])
            events.extend((ns,obj) for obj in guard.motor_events(buf))
        if p[8:11]==b"S\x03\x02":
            tx.append((ns,p[64:]))
    off=next(ns for ns,p in tx if p[0]==10)
    last,p=next((ns,p) for ns,p in reversed(tx) if ns<off and p[0]==23)
    start=next(guard.width(v["motor"]["Position"]) for t,v in reversed(events) if t<last and isinstance(v,dict))
    idx=next(i for i,(t,v) in enumerate(events) if last<t<off and isinstance(v,dict) and v["motor"]["Position"]==0)
    end=next(i for i in range(idx+1,len(events)) if isinstance(events[i][1],dict))
    good=events[idx-1][1]
    part=events[idx:end+1]
    real=run(part,p,start,good)
    isolated=run([part[0],part[-1]],p,start,good)
    assert real["fault"]=="consecutive invalid motor reports" and real["disable_from_first_ms"]==6.955
    assert isolated["fault"] is None and isolated["position_write_times_ms"]==[18.29]
    timed=run([part[0]],p,start,good,tick_at=.02501)
    assert timed["fault"]=="25 ms without a fresh complete report" and not timed["position_write_times_ms"]
    return dict(raw_order=[dict(ms=(ns-part[0][0])/1e6,
             event=v.kind if isinstance(v,guard.BadFrame) else f"angle={v['motor']['Position']}") for ns,v in part],
             real=real,isolated_counterfactual=isolated,freshness_timeout=timed)


def double_zero(path):
    rows=json.loads(path.read_bytes())["zeros"]["frames"]
    i=next(i for i,r in enumerate(rows) if r["width_mm"]==0)
    good=json.loads(rows[i-1]["usb_frame"])
    two=[(row["rx_ns"],json.loads(row["usb_frame"])) for row in rows[i:i+2]]
    assert all(v["motor"]["Position"]==0 for _,v in two)
    p=bytes([23])+struct.pack("<f",good["motor"]["Position"])+b"\r\n"
    out=run(two,p,guard.width(good["motor"]["Position"]),good)
    expected=round((two[1][0]-two[0][0])/1e6,3)
    assert out["fault"]=="consecutive invalid motor reports" and out["disable_from_first_ms"]==expected
    return out


def injected_cases():
    def sample(angle, speed=0., voltage=24.2, status="0x40"):
        return {"motor":{"Position":angle,"Speed":speed,"Current":0},
                "motorstatus":{"Voltage":voltage,"Status":status}}
    good=sample(.7694)
    target=bytes([23])+struct.pack("<f",.7694)+b"\r\n"
    cases={
        "nonzero_jump_returns":([sample(1.3),good],None),
        "next_frame_outside_reference":([sample(0),sample(.82)],"jump review did not return to the last valid width"),
        "two_nonzero_jumps":([sample(1.25),sample(1.30)],"consecutive invalid motor reports"),
        "jump_with_reverse_velocity":([sample(1.25,.8)],"reverse response"),
        "jump_with_overspeed":([sample(0,-3)],"speed exceeded 2 rad/s"),
        "jump_with_undervoltage":([sample(0,voltage=12)],"drive state, voltage or encoder range"),
        "jump_with_fault_status":([sample(0,status="0x01")],"drive state, voltage or encoder range")}
    findings={}
    for name,(samples,expected) in cases.items():
        outcome=run([(i*6_000_000,v) for i,v in enumerate(samples)],target,59.,good)
        assert outcome["fault"]==expected,(name,outcome)
        if expected is not None:
            assert outcome["disable_from_first_ms"]==(len(samples)-1)*6
        findings[name]=outcome["fault"] or "recovered"
    return findings


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("today","double","old","replacement","stall"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    baseline=json.loads((REPORTS/"piper_pika_settling_20261203"/"regression.json").read_bytes())
    movement={"close15":manual(a.old/"sdk-1795771313479386767.json"),"close40":manual(a.old/"sdk-1795782406700225426.json"),
              "open60":replacement(a.replacement)}
    motion={k:compare(v)["selected"] for k,v in movement.items()}
    assert all(motion[k]==baseline[k]["selected"] for k in motion)
    print(json.dumps(dict(today=inspect_capture(a.today),archived_double_zero=double_zero(a.double),
        physical_regression=motion,directed_fault_checks=injected_cases(),no_motion_retries=captures(a.stall),synthetic_retry=recovery_test(),
        hashes={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in (("today",a.today),("double",a.double),("stall",a.stall))}),indent=2))
