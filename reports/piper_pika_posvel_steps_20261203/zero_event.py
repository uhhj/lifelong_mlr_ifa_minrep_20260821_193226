"""Align the false overshoot with individual received USB motor objects."""
import argparse
import bisect
import json
from pathlib import Path

from read_wire import MOTOR, packets, width


def audit(directory):
    raw=bytearray()
    offsets, times, writes = [], [], []
    for ns,p in packets(directory/"wire.pcap"):
        if p[8:11]==b"C\x03\x82" and len(p)>64:
            offsets.append(len(raw))
            times.append(ns)
            raw.extend(p[64:])
        elif p[8:11]==b"S\x03\x02":
            writes.append((ns,p[64]))
    disable=next(ns for ns,op in writes if op==10)
    last_target=max(ns for ns,op in writes if op==23 and ns<disable)
    markers=[m.start() for m in MOTOR.finditer(raw)]
    data=[]
    for a,b in zip(markers,markers[1:]):
        chunk=bytes(raw[a:b]).strip()
        end=a+len(bytes(raw[a:b]).rstrip())-1
        ns=times[bisect.bisect_right(offsets,end)-1]
        if abs(ns-disable)>32_000_000: continue
        try:
            motor=json.loads(chunk)["motor"]
        except (KeyError,ValueError):
            data.append(dict(ns=ns, valid=False, reason="incomplete object"))
            continue
        angle=motor.get("Position")
        data.append(dict(ns=ns, valid=angle is not None, position_key=next((k for k in motor if "osition" in k),None),
                         position_rad=angle, misspelled_value=motor.get("PPosition"),
                         width_mm=round(width(angle),5) if angle is not None else None,
                         speed_rad_s=motor.get("Speed"), current_raw=motor.get("Current")))
    bad=next(i for i,v in enumerate(data) if v.get("position_key")=="PPosition")
    prior, corrupt, following=data[bad-1:bad+2]
    assert prior["valid"] and following["valid"] and not corrupt["valid"]
    log=[json.loads(x) for x in (directory/"live.jsonl").read_bytes().splitlines()]
    cut=next(i for i,v in enumerate(log) if v["event"]=="disable_write_return")
    false_zero=log[cut-1]
    assert false_zero["event"]=="feedback" and false_zero["mm"]==false_zero["rad"]==0
    assert false_zero["velocity"]==corrupt["speed_rad_s"] and false_zero["current"]==corrupt["current_raw"]
    assert not any(op==23 and corrupt["ns"]<t<following["ns"] for t,op in writes)
    return dict(after_last_target_ms=round((corrupt["ns"]-last_target)/1e6,3),
                next_valid_ms=round((following["ns"]-corrupt["ns"])/1e6,3),
                ros_report=dict(width_mm=false_zero["mm"],angle_rad=false_zero["rad"],error=false_zero["error"]),
                received=[{**v,"ms_from_disable":round((v["ns"]-disable)/1e6,3)} for v in (prior,corrupt,following)],
                source_reference="serial_gripper_imu.cpp:691,754-780")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    print(json.dumps(audit(p.parse_args().directory),indent=2))
