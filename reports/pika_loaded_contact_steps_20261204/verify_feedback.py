"""Replay the loaded capture and inject CAN, temperature and current events without any device."""
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import io
import json
import struct
import sys
from can_alarm import inspect, latch, FRAME, AxisAlarm
from load_limits import SustainedCurrent, valid_temperature_stop

directory, bench, capture, reports = map(Path,sys.argv[1:])
sys.path.insert(0,str(bench));sys.path.insert(0,str(reports/"piper_pika_three_way_20261204"))
from compare import collect, packets
from strict_transport import ON

def instance(root):
    spec=importlib.util.spec_from_file_location("offline_wire",directory/"wire_guard_thermal.py")
    obj=importlib.util.module_from_spec(spec)
    sys.argv=["offline",str(root)]
    spec.loader.exec_module(obj)
    assert not (obj.LIVE or obj.SHARED)
    return obj

def usb(sig,data):
    p=bytearray(64);p[8:11]=sig
    return bytes(p)+data
def feed(g,t,driver=34,motor=30,current=0,enabled=False):
    s=dict(Voltage=24.2,DriverTemp=driver,MotorTemp=motor,BusCurrent=0,Status="0x40" if enabled else "0x00")
    r=dict(motor=dict(Position=1.1555,Speed=0,Current=current),motorstatus=s)
    g.packet(t,usb(b"C\x03\x82",(json.dumps(r)+"\r\n").encode()))

with TemporaryDirectory() as temp,redirect_stdout(io.StringIO()):
    root=Path(temp);(root/"trial.json").write_text(json.dumps({"stage":"loaded","start_mm":65.849}))
    orig=instance(root)
    for t,p in packets(capture): orig.packet(t,p)
    assert orig.guard.fault and "1 A" in str(orig.guard.fault)
    for source in ("driver","motor"):
        test=instance(root);base=1_000_000_000
        feed(test,base);test.packet(base+1_000_000,usb(b"S\x03\x02",ON))
        assert test.guard.enabled
        feed(test,base+5_000_000,55,55,enabled=True); assert not test.guard.fault
        feed(test,base+10_000_000,56 if source=="driver" else 55,56 if source=="motor" else 55,enabled=True)
        assert "temperature" in str(test.guard.fault)
    hot=instance(root);feed(hot,base,driver=56);hot.packet(base+1_000_000,usb(b"S\x03\x02",ON))
    assert hot.guard.fault and not hot.guard.enabled
    for code,value in ((0x254,-2),(0x262,64)):
        payload=bytearray(8)
        if code<0x260:payload[:2]=value.to_bytes(2,"big",signed=True)
        else:payload[5]=value
        raw=FRAME.pack(code,8,bytes(payload))
        calls=[]
        (root/"motion_phase_entered").touch()
        try: inspect(raw,3_000_000_011,800)
        except AxisAlarm as e:latch(root,e,lambda:calls.append("disabled"))
        else:raise AssertionError("CAN alarm missed")
        record=json.loads((root/"fixture_fault").read_bytes())
        assert calls==["disabled"] and record["can_id"]==hex(code) and record["data"]==payload.hex()
        assert record["socket_frame"]==raw.hex() and record["wall_ns"]==3_000_000_011
    assert inspect(FRAME.pack(0x254,8,bytes(8)),1,2)==0x254

candidate=SustainedCurrent()
for i in range(41):
    assert candidate.update(i*5_000_000,1301)==(i==40)
reset=SustainedCurrent()
for i in range(50):
    assert not reset.update(i*5_000_000,1300 if i in (0,30) else -1301)
try:reset.update(300_000_000,1301)
except ValueError:pass
else:raise AssertionError("25 ms feedback gap was accepted")
writes,reports,_=collect(capture)
close=next(w.t for w in writes if w.raw[0]==23);off=next(w.t for w in writes if w.raw[0]==10)
active=[(t,r) for t,r in reports if close<=t<off and r["motorstatus.Status"]=="0x40" and 0<=r["motor.Position"]<=1.67 and abs(r["motor.Current"])<=10000]
candidate=SustainedCurrent()
hits=sum(candidate.update(t,r["motor.Current"]) for t,r in active)
def span(key):return [min(r[key] for _,r in active),max(r[key] for _,r in active)]
summary=dict(capture_valid_enabled_reports=len(active),active_max_abs_current=max(abs(r["motor.Current"]) for _,r in active),
    motor_temp_C=span("motorstatus.MotorTemp"),driver_temp_C=span("motorstatus.DriverTemp"),
    candidate_current_hits=hits,temperature_hits=sum(valid_temperature_stop({"motorstatus":{"DriverTemp":r["motorstatus.DriverTemp"],"MotorTemp":r["motorstatus.MotorTemp"]}}) for _,r in active),
    actual_stop=orig.guard.fault,synthetic_checks=["both temperature channels","hot at enable","CAN 0x254 speed and 0x262 status","200 ms boundary","interrupted overcurrent","25 ms feedback gap"])
(directory/"feedback_result.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,ensure_ascii=False))
