"""Replay actual USB boundaries into the bench reader, with writes redirected to memory."""
import argparse
import copy
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"piper_b1_pika_root_cause_audit_20261202"))
from audit import packets
from strict_transport import BadFrame, Boundary, OFF, ON, motor_events


def replay_window(path, case):
    buf=bytearray()
    frames=[]
    writes=[]
    for t,p in packets(path):
        if p[8:11]==b"C\x03\x82" and len(p)>64:
            buf.extend(p[64:])
            frames.extend((t,obj) for obj in motor_events(buf))
        elif p[8:11]==b"S\x03\x02":
            writes.append((t,p[64:]))
    disable=next(t for t,p in writes if p==OFF)
    last_t,target=next((t,p) for t,p in reversed(writes) if t<disable and p[0]==23)
    # Rebuild the real command direction using the last pre-target feedback.
    pre=next(v for t,v in reversed(frames) if t<last_t and isinstance(v,dict))
    if case=="PPosition":
        event=next(i for i,(t,v) in enumerate(frames) if disable-20_000_000<t<disable
                   and isinstance(v,BadFrame) and v.kind=="misspelled_Position")
    else:
        event=next(i for i,(t,v) in enumerate(frames) if disable-20_000_000<t<disable
                   and isinstance(v,dict) and v["motor"]["Position"]==-2.)
    origin=frames[event][0]
    end=next(i for i in range(event+1,len(frames)) if isinstance(frames[i][1],dict)
             and 0<=frames[i][1]["motor"]["Position"]<=1.67)
    history=frames[event-1:end+1]
    if case=="isolated_negative":
        # Explicit counterfactual, retaining measured timestamps and all good frames.
        history=[x for x in history if not isinstance(x[1],BadFrame)]
    now=[0.]
    output,events=[],[]
    def record(name,**data):
        events.append(dict(t_ms=round(now[0]*1000,4),event=name,**data))
    gate=Boundary(lambda p:output.append((now[0],p[0])),record,lambda:now[0])
    initial=copy.deepcopy(pre)
    initial["motorstatus"]["Status"]="0x00"
    gate.accept(initial)
    gate.command(ON)
    gate.accept(pre)
    gate.command(target)
    assert [p for _,p in output]==[11,23]
    output.clear()
    events.clear()
    now[0]=.001
    gate.accept(history[0][1])
    gate_clock_offset=.001+(origin-history[0][0])/1e9
    begin=gate_clock_offset
    for t,obj in history[1:]:
        now[0]=gate_clock_offset+(t-origin)/1e9
        gate.accept(obj)
        if t<frames[end][0]:
            # Challenge the actual outbound gate on each rejected input.
            gate.command(target)
    assert not any(op==23 for _,op in output)
    gate.flush_position()
    if case=="actual_negative":
        assert gate.fault=="consecutive invalid motor reports" and [op for _,op in output]==[10]
    else:
        assert gate.fault is None and gate.bad_since is None
        assert [op for _,op in output]==[23]
    return dict(result=gate.fault or "recovered",next_good_ms=round((frames[end][0]-origin)/1e6,3),
                replayed_order=[("bad:"+v.kind if isinstance(v,BadFrame) else v["motor"]["Position"]) for _,v in history[1:]],
                actual_historical_disable_after_first_bad_ms=round((disable-origin)/1e6,3),
                position_writes_during_hold=0,counts=dict(gate.bad_counts),
                events=[{**e,"t_ms":round(e["t_ms"]-begin*1000,3)} for e in events])


def injections():
    target=bytes([23])+struct.pack("<f",.69)+b"\r\n"
    def sample(angle=.70,speed=0.,voltage=24.2,status="0x40"):
        return dict(motor=dict(Position=angle,Speed=speed,Current=0),motorstatus=dict(
            Voltage=voltage,DriverTemp=32,MotorTemp=30,BusCurrent=0,Status=status))
    verdicts={}
    for case in ("two_out_of_range","missing_then_out_of_range","timeout","reverse_speed",
                 "reverse_displacement","valid_zero","status_during_bad_angle","voltage_during_bad_angle",
                 "moving_bad_angle","within_tolerance","corrupt_with_reverse_speed"):
        t=[0.];out=[]
        g=Boundary(lambda p:out.append(p[0]),lambda *args,**kw:None,lambda:t[0])
        g.accept(sample(.9,status="0x00"));g.command(ON);g.accept(sample(.9));g.command(target)
        g.accept(sample());t[0]=.004
        initial=BadFrame("missing_field") if case=="missing_then_out_of_range" else sample(-2)
        if case=="status_during_bad_angle":initial=sample(-2,status="0x01")
        if case=="voltage_during_bad_angle":initial=sample(-2,voltage=2.0)
        if case=="moving_bad_angle":initial=sample(-2,speed=-.4)
        if case=="corrupt_with_reverse_speed":
            broken=sample(speed=.5)
            broken["motor"]["PPosition"]=broken["motor"].pop("Position")
            initial=next(motor_events(bytearray(json.dumps(broken).encode())))
        g.accept(initial);g.command(target)
        t[0]=.010
        if case in ("two_out_of_range","missing_then_out_of_range"):g.accept(sample(-2))
        if case=="timeout":t[0]=.030;g.tick()
        if case=="reverse_speed":g.accept(sample(speed=.55))
        if case=="reverse_displacement":g.accept(sample(.72))
        if case=="valid_zero":g.accept(sample(0))
        if case=="within_tolerance":g.accept(sample())
        if case=="within_tolerance":
            assert out==[11,23] and not g.fault
            g.flush_position()
            assert out==[11,23,23]
        else:
            g.command(target)
            assert out==[11,23,10] and g.fault,(case,out,g.fault)
        verdicts[case]=g.fault or "recovered"
    return verdicts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stock_pcap",type=Path)
    p.add_argument("strict_pcap",type=Path)
    a=p.parse_args()
    print(json.dumps(dict(stock=replay_window(a.stock_pcap,"PPosition"),
                          strict=replay_window(a.strict_pcap,"actual_negative"),
                          isolated_negative_counterfactual=replay_window(a.strict_pcap,"isolated_negative"),
                          injections=injections(),sha256={f.name+":"+f.parent.name:hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in (a.stock_pcap,a.strict_pcap)}),indent=2))


if __name__=="__main__":
    main()
