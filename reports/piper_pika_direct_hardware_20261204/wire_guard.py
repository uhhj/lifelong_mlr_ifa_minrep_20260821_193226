"""Independently inspect usbmon; the only physical write this watcher can make is OFF."""
import json
import os
from pathlib import Path
import struct
import sys
import time

from strict_transport import Boundary, motor_events, OFF, ON, CURRENT, width
from settling import ReverseGuard

LIVE = len(sys.argv) == 2
root=Path(sys.argv[1])
clock=time.time if LIVE else lambda: virtual[0]
virtual=[0.]
serial_fd=None
ready=root/"guard_ready"
stopped=root/"guard_stop"
stream=bytearray()
goals=[]
enabled_count=0
speed_count=0
permitted=[70.]+[35.,66.]*20
last_off=False


def log(name,**details):
    print(json.dumps(dict(event=name,wall_ns=time.time_ns(),**details)),flush=True)


def disable(p):
    assert p==OFF
    if LIVE:
        stopped.touch()
        ready.unlink(missing_ok=True)
        if os.write(serial_fd,OFF)!=7:
            raise RuntimeError("independent disable write failed")
    log("guard_disable")


guard=Boundary(disable,log,clock=clock)


def packet(ns,p):
    global enabled_count,speed_count,last_off
    if not LIVE:
        virtual[0]=ns/1e9
    sig=p[8:11]
    if sig==b"C\x03\x82" and len(p)>64:
        stream.extend(p[64:])
        for obj in motor_events(stream):
            ok=guard.accept(obj)
            if LIVE:
                if ok and not guard.fault and guard.bad_since is None and guard.ready and 0<=time.time_ns()-ns<20_000_000:
                    ready.touch()
                else:
                    ready.unlink(missing_ok=True)
        return
    if sig!=b"S\x03\x02": return
    cmd=p[64:]
    if cmd==OFF:
        guard.enabled=False
        guard.goal=None
        last_off=True
        return
    if guard.fault:
        if LIVE: disable(OFF)
        return
    if cmd==CURRENT and not guard.enabled: return
    if cmd==ON:
        enabled_count+=1
        if (guard.enabled or not guard.ready or guard.status!="0x00" or guard.bad_since is not None or
                guard.last_good is None or clock()-guard.last_good>.025 or
                (enabled_count==1 and abs(guard.mm-75)>2) or enabled_count>2):
            guard.stop("unexpected enable or starting feedback")
            return
        guard.enabled=True
        guard.goal=None
        return
    if not guard.enabled or guard.bad_since is not None or guard.status!="0x40":
        guard.stop("write outside valid enabled feedback")
        return
    if cmd==struct.pack("<Bff2s",13,.2,.2,b"\r\n") and not speed_count and not goals:
        speed_count+=1
        return
    if len(cmd)!=7 or cmd[0]!=23 or cmd[-2:]!=b"\r\n" or speed_count!=1:
        guard.stop("unexpected output frame")
        return
    target=width(struct.unpack_from("<f",cmd,1)[0])
    if last_off and enabled_count==2 and goals:
        expected=goals[-1]
    elif len(goals)<len(permitted):
        expected=permitted[len(goals)]
    else:
        guard.stop("unexpected extra target")
        return
    if not abs(target-expected)<.03:
        guard.stop("target differs from planned step")
        return
    last_off=False
    goals.append(target)
    guard.start=guard.mm
    guard.goal=target
    guard.entered_goal_band=False
    guard.reverse_guard=ReverseGuard()


def run():
    global serial_fd
    if LIVE:
        serial_fd=os.open("/dev/ttyUSB0",os.O_NOCTTY|os.O_NONBLOCK|os.O_WRONLY)
    try:
        with (root/"wire.pcap").open("rb",buffering=0) as wire:
            header=bytearray()
            buf=bytearray()
            while not LIVE or not (root/"watch_end").exists():
                data=wire.read(65536)
                if not data:
                    if not LIVE: break
                    guard.tick()
                    time.sleep(.001)
                    continue
                buf.extend(data)
                if not header:
                    if len(buf)<24: continue
                    header.extend(buf[:24]); del buf[:24]
                    if header[:4]!=bytes.fromhex("d4c3b2a1") or struct.unpack_from("<I",header,20)[0]!=220:
                        raise RuntimeError("unsupported pcap")
                while len(buf)>=16:
                    sec,usec,size,total=struct.unpack_from("<IIII",buf)
                    if not 64<=size<=65535 or size!=total: raise RuntimeError("short capture")
                    if len(buf)<size+16:break
                    p=bytes(buf[16:size+16]); del buf[:size+16]
                    ns=sec*10**9+usec*1000
                    if LIVE and guard.enabled and time.time_ns()-ns>25_000_000:
                        guard.stop("monitor lag over 25 ms")
                    packet(ns,p)
    finally:
        if LIVE:
            if guard.enabled:
                disable(OFF)
            os.close(serial_fd)
    log("guard_end",goals=goals,speed_writes=speed_count,enables=enabled_count)


if __name__=="__main__": run()
