"""Use in-memory usbmon-style records, never an actual device."""
import importlib.util
import json
from pathlib import Path
import struct
import sys

folder = Path(sys.argv[1])
sys.argv = ["wire_guard.py", str(folder), "offline"]
def case(name, variant):
    spec = importlib.util.spec_from_file_location("guard_"+name,folder/"wire_guard.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    stamp = 1_000_000_000
    def emit(sig,payload,dt=5):
        nonlocal stamp
        stamp += dt*1_000_000
        header=bytearray(64)
        header[8:11]=sig
        g.packet(stamp,bytes(header)+payload)
    def rx(angle, speed=0, enabled=True, broken=False):
        m={"PPosition" if broken else "Position":angle,"Speed":speed,"Current":0}
        s={"Voltage":24.2,"DriverTemp":31,"MotorTemp":25,"BusCurrent":0,"Status":"0x40" if enabled else "0x00"}
        emit(b"C\x03\x82",json.dumps({"motor":m,"motorstatus":s}).encode()+b"\r\n")
    def tx(p):
        emit(b"S\x03\x02",p,1)
    rx(1.2944,enabled=False)
    tx(g.CURRENT)
    tx(g.ON)
    rx(1.2944)
    tx(struct.pack("<Bff2s",13,.2,.2,b"\r\n"))
    lo,hi=0,1.67
    for _ in range(45):
        mid=(lo+hi)/2
        if g.width(mid)<70: lo=mid
        else: hi=mid
    target=(lo+hi)/2
    tx(struct.pack("<Bf2s",23,target,b"\r\n"))
    if variant=="normal":
        for i in range(1,11): rx(1.2944+(target-1.2944)*i/10,-.7)
        rx(target)
        tx(g.OFF)
        rx(target,enabled=False)
    elif variant=="reverse":
        rx(1.31,.81)
    else:
        rx(1.2944,broken=True)
        rx(1.2944,broken=True)
    assert g.enabled_count==1 and g.speed_count==1 and len(g.goals)==1
    if variant=="normal": assert not g.guard.fault and not g.guard.enabled
    elif variant=="reverse": assert g.guard.fault=="reverse response"
    else: assert g.guard.fault=="consecutive invalid motor reports"
    return g.guard.fault
out={v:case(v,v) for v in ("normal","reverse","badpair")}
print(json.dumps(out))
