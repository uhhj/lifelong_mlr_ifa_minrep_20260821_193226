"""Replay usbmon arrivals through the tested transport with all writes kept in memory."""
import argparse
import importlib.util
import json
from pathlib import Path
import struct
import sys

HERE=Path(__file__).resolve().parent
sys.path.append(str(HERE.parent/"piper_pika_settling_20261203"))
from strict_transport import Boundary, motor_events, OFF, width
from regression import manual, replacement, settling_capture, compare
from timing import packets


def captures(path):
    now=[0.]
    writes=[]
    events=[]
    b=Boundary(lambda p:writes.append((now[0],p)),
               lambda event,**kv:events.append((now[0],event,kv)), lambda:now[0])
    data=bytearray()
    last=0.
    pos=[]
    for ns,raw in packets(path):
        now[0]=ns/1e9
        tag=raw[8:11]
        if tag==b"S\x03\x02":
            p=raw[64:]
            if p==OFF:
                break
            if p[0]==23:
                pos.append(now[0])
                last=now[0]
            b.command(p)
        elif tag==b"C\x03\x82" and len(raw)>64:
            data.extend(raw[64:])
            for obj in motor_events(data):
                b.accept(obj)
            b.flush_position()
            b.check_retry()
    retries=[round((t-last)*1000,3) for t,k,v in events if k=="no_motion_retry"]
    assert len(pos)==9 and len(retries)==2 and all(t>=last+.2 for t,k,v in events if k=="no_motion_retry")
    assert b.fault=="no gripper response to three identical position writes"
    assert [p for t,p in writes if t>=last][:3]==[writes[-2][1]]*3
    assert writes[-1][1]==OFF
    return dict(first_eight_retry_count=0,last_repeats_ms=retries,
                hypothetical_disable_ms=round((writes[-1][0]-last)*1000,3))


def negative_tests(base):
    spec=importlib.util.spec_from_file_location("previous_communication_cases", HERE.parent/"piper_pika_recheck_20261203"/"replay.py")
    previous=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    assert previous.Boundary is Boundary
    out=previous.injections()
    for case,name,which in (("wrong_key","posvel_steps_2wBd","PPosition"),("double_bad","posvel_steps_xtPE","actual_negative"),
                            ("single_bad","posvel_steps_xtPE","isolated_negative")):
        result=previous.replay_window(base/name/"wire.pcap",which)
        out[case]=dict(position_writes_during_hold=result["position_writes_during_hold"],result=result["result"])
    return out


def recovery_test():
    from strict_transport import ON
    now=[0.]
    writes=[]
    g=Boundary(lambda p:writes.append((now[0],p)),lambda *a,**k:None,lambda:now[0])
    def report(rad=.69,speed=0.,status="0x40"):
        return dict(motor=dict(Position=rad, Speed=speed, Current=0),
                    motorstatus=dict(Voltage=24.2,Status=status))
    p=bytes([23])+struct.pack("<f",1.15)+b"\r\n"
    g.accept(report(status="0x00"))
    g.command(ON)
    g.accept(report())
    g.command(p)
    for i in range(1,135):
        now[0]=i*.005
        if i==40:
            g.reject("test_bad_frame")
        else:
            g.accept(report(.69 if len(writes)<3 or i<54 else .75))
        g.check_retry()
    assert [p[0] for _,p in writes]==[11,23,23] and writes[1][1]==writes[2][1] and writes[2][0]>=.225 and not g.fault
    return dict(position_writes=2,repeat_ms=round(writes[2][0]*1000,3),repeat_during_hold=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("prior","old","replacement"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    baseline=json.loads((HERE.parent/"piper_pika_settling_20261203"/"regression.json").read_bytes())
    cases={"settling":settling_capture(a.prior/"posvel_steps_xenM"/"wire.pcap"),
           "close15":manual(a.old/"sdk-1795771313479386767.json"),"close40":manual(a.old/"sdk-1795782406700225426.json"),
           "open60":replacement(a.replacement)}
    result={k:compare(v)["selected"] for k,v in cases.items()}
    assert result=={k:baseline[k]["selected"] for k in cases}
    print(json.dumps(dict(unchanged_motion_stops=result,stall=captures(a.prior/"posvel_steps_kglp"/"wire.pcap"),
                          synthetic_recovery=recovery_test(),communication=negative_tests(a.prior)),indent=2))
