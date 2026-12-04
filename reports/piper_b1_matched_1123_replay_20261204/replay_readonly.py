"""Exercise PassiveFingers with memory-only serial input and the historic bench fault examples."""
from collections import deque
import importlib.util
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

def load(source,name):
    spec=importlib.util.spec_from_file_location(name,source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def feedback(rad=1.188,volts=24.2,stat="0x00",speed=0,current=0):
    return json.dumps(dict(motor=dict(Position=rad,Speed=speed,Current=current),
             motorstatus=dict(Voltage=volts,Status=stat)),separators=(",",":")).encode()+b"\r\n"

def replay(module, frames):
    reader=module.PassiveFingers.__new__(module.PassiveFingers)
    reader.fd=-999
    reader.queue=deque(maxlen=512)
    reader.lock=threading.Lock()
    reader.end=threading.Event()
    reader.error=reader.stop_frame=reader.last_discarded=None
    state=SimpleNamespace(active=True,widths=deque())
    data=iter(block for frame in frames+[feedback()] for block in (frame[:12],frame[12:]))
    def mock_read(*args):
        try:return next(data)
        except StopIteration:
            reader.end.set()
            return b"\n"
    with patch.object(module.select,"select",return_value=([reader.fd],[],[])), patch.object(module.os,"read",mock_read):
        reader.read()
    detail=None
    try:reader.drain(state)
    except ValueError as exc:detail=str(exc)
    report=reader.stop_evidence() if hasattr(reader,"stop_evidence") else None
    if report is not None:
        json.dumps(report,allow_nan=False)
        assert report["source_mono_ns"] <= report["detected_mono_ns"]
    return detail,report,len(state.widths)

old=load(Path(sys.argv[1]),"original")
new=load(Path(sys.argv[2]),"diagnostic")
runner=Path(sys.argv[3]).read_text(encoding="utf-8")
assert runner.index("evidence = gripper.stop_evidence()") > runner.index("STOP 未确认")
assert "os.fsync(file.fileno())" in runner
l=-1.0; h=3.0
for _ in range(60):
    m=(l+h)/2
    if new.width(m)<66:l=m
    else:h=m
angle=(l+h)/2
ok=feedback(angle)
badkey=feedback(angle).replace(b'"Position"',b'"PPosition"')
cases=dict(normal=([ok,ok],None),
    earlier_bad_key=([ok,badkey,ok],None),
    zero=([ok,feedback(0),ok],"opening_outside_64_68_mm"),
    outside=([ok,feedback(angle+.08),ok],"opening_outside_64_68_mm"),
    enabled=([ok,feedback(angle,stat="0x40"),ok],"unexpected_enabled"),
    drive_fault=([ok,feedback(angle,stat="0x02"),ok],"nonzero_drive_status"),
    corrupted_range=([ok,feedback(-2.68e154,current=1068725436),ok],"invalid_feedback"),
    undervoltage=([ok,feedback(angle,volts=2.0),ok],"invalid_feedback"),
    nonfinite=([ok,feedback(angle,current=float("nan")),ok],"invalid_feedback"),
    preceding_malformed=([ok,badkey,feedback(0),ok],"opening_outside_64_68_mm"))
summary={}
for name,(frames,expected) in cases.items():
    legacy,_,old_accepted=replay(old,frames)
    stop,evidence,accepted=replay(new,frames)
    assert bool(legacy)==bool(stop)==bool(expected) and old_accepted==accepted
    if expected:
        if name=="preceding_malformed":
            assert bytes.fromhex(evidence["last_discarded"]["raw_hex"])==badkey
        triggered=next(i for i in range(1,len(frames)) if frames[i]!=ok and frames[i]!=badkey)
        assert bytes.fromhex(evidence["raw_hex"])==frames[triggered]
        assert evidence["reason"]==expected and accepted==1
    summary[name]=dict(stops=bool(stop),branch=expected,accepted_before_stop=accepted,
                       timestamp_and_exact_trigger_frame=bool(evidence))
print(json.dumps(summary,indent=2))
