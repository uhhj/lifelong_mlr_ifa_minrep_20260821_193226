"""Reproduce the enable/stop race and exercise real active-current protection offline."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile

root, capture, reports = map(Path, sys.argv[1:])
sys.path.insert(0,str(root))
sys.path.insert(0,str(reports/"piper_pika_three_way_20261204"))
from compare import collect, packets
from stop_confirmation import ConfirmOff

w,frames,_=collect(capture)
origin=next(x.t for x in w if x.raw[0]==11)
first_off=next(x.t for x in w if x.raw[0]==10)
confirm=ConfirmOff(0)
events=[]
for t,f in frames:
    if t < first_off:continue
    res=confirm.sample((t-first_off)/1e9,f["motorstatus.Status"],f["motor.Speed"],True)
    if res!="wait":events.append((res,(t-origin)/1e6))
assert len(events)==1 and events[0][0]=="off"
assert not any(e[0]=="confirmed" for e in events)
cases=[("normal", [("0x00",0, True)]*202,False,True),
       ("stuck enabled",[("0x40",0,True)]*202,True,False),
       ("no valid frames",[("0x00",0,False)]*202,False,False),
       ("late enabled then OFF",[("0x00",0,True)]*20+[("0x40",0,True)]*25+[("0x00",0,True)]*160,True,True),
       ("motion after OFF",[("0x00",.01,True)]*202,False,False)]
for name,sequence,off,confirmed in cases:
    state=ConfirmOff(0)
    values=[state.sample(i*.005,*s) for i,s in enumerate(sequence)]
    assert values.count("off")==int(off) and ("confirmed" in values)==confirmed,name
    assert all(i*.005>=1.0 for i,x in enumerate(values) if x=="confirmed")
def packet(sig,data):
    hdr=bytearray(64); hdr[8:11]=sig
    return bytes(hdr)+data
with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
    path=Path(tmp)
    (path/"trial.json").write_text(json.dumps(dict(start_mm=46.904,stage="loaded",close_mm=38.,cycles=1)))
    spec=importlib.util.spec_from_file_location("guard_offline",root/"wire_guard.py")
    mod=importlib.util.module_from_spec(spec)
    sys.argv=["offline",str(path)]
    spec.loader.exec_module(mod)
    for t,p in packets(capture):
        mod.packet(t,p)
    assert mod.corrected_off and mod.guard.fault is None and not mod.goals
    def test(t,status,cur,bus=0,speed=0):
        obj=dict(motor=dict(Position=.88,Speed=speed,Current=cur),motorstatus=dict(
            Voltage=24.2,MotorTemp=30,DriverTemp=35,BusCurrent=bus,Status=status))
        mod.packet(t,packet(b"C\x03\x82",(json.dumps(obj)+"\r\n").encode()))
    mod.guard.enabled=True;mod.guard.last_good=None;mod.guard.clock=lambda: 1.0;mod.guard.last_good=1.0
    test(origin+3_000_000_000,"0x40",-1003)
    assert "1 A" in str(mod.guard.fault)
print(json.dumps(dict(replay_first_corrective_at_ms=events[0][1],
                      original_capture_false_confirmations=0,
                      active_current_trip_preserved=True, shutdown_cases=[c[0] for c in cases])))
