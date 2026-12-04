"""Independently inspect usbmon; the only physical write this watcher can make is OFF."""
import json
import os
from pathlib import Path
import fcntl
import struct
import sys
import time

from strict_transport import Boundary, motor_events, OFF, ON, CURRENT, width
from settling import ReverseGuard

LIVE = __name__ == "__main__" and len(sys.argv) == 2
SIM = os.environ.get("PIKA_BENCH_SIM") == "1"
SHARED = LIVE or SIM
root = Path(os.environ.get("PIKA_BENCH_ROOT","/trial")) if SIM else Path(sys.argv[1])
file_lock = (root/"decision.lock").open("a+b") if SHARED else None
accepted_file = (root/"accepted.jsonl").open("x",buffering=1) if SHARED else None
clock=time.time if SHARED else lambda: virtual[0]
virtual=[0.]
serial_fd=None
ready=root/"guard_ready"
stopped=root/"guard_stop"
stream=bytearray()
goals=[]
enabled_count=0
speed_count=0
cfg=json.loads((root/"trial.json").read_text())
stage=cfg["stage"]
speed_at=None
last_pos_time=None
last_reenable=None
retrying=False
rep=0
leg=0
position_closed=False
initial=cfg["start_mm"]
assert cfg["close_mm"] in (41.,38.,37.5,37.,36.5) and cfg["cycles"] in (1,5)
sequence=[cfg["close_mm"],66.]*cfg["cycles"]
last_off=False
last_temperature=None
pending_off = None
seen_active = False
corrected_off = False


def log(name,**details):
    print(json.dumps(dict(event=name,wall_ns=time.time_ns(),**details)),flush=True)


def disable(p):
    assert p==OFF
    if SHARED:
        stopped.touch()
        ready.unlink(missing_ok=True)
        if LIVE and os.write(serial_fd,OFF)!=7:
            raise RuntimeError("independent disable write failed")
    log("guard_disable")


guard=Boundary(disable,log,clock=clock)


def packet(ns,p):
    global enabled_count,speed_count,last_off,last_temperature,pending_off,seen_active,corrected_off
    if not SHARED:
        virtual[0]=ns/1e9
    sig=p[8:11]
    if sig==b"C\x03\x82" and len(p)>64:
        stream.extend(p[64:])
        for obj in motor_events(stream):
            if SHARED:
                fcntl.flock(file_lock,fcntl.LOCK_EX)
            try:
                ok=guard.accept(obj)
                if ok and guard.status=="0x40":
                    if pending_off is not None and not corrected_off and (not seen_active or ns-pending_off>=180_000_000):
                        corrected_off=True
                        log("enabled_after_stop",source_ns=ns)
                        disable(OFF)
                    seen_active=True
                if ok:
                    last_temperature=max(obj["motorstatus"]["DriverTemp"],obj["motorstatus"]["MotorTemp"])
                if ok and guard.enabled and last_temperature>55:
                    guard.stop("motor or driver temperature exceeded 55 C")
                if (ok and guard.enabled and abs(obj["motor"]["Current"])>=1000
                        and (guard.status=="0x40" or obj["motorstatus"]["BusCurrent"]!=0
                             or obj["motor"]["Speed"]!=0)):
                    # A stationary disabled frame can retain the previous operation's phase current.
                    guard.stop("measured motor current reached configured 1 A")
                if guard.enabled and SHARED and (root/"fixture_fault").exists():
                    guard.stop("fixture supervision fault")
                if SHARED:
                    now=time.time_ns()
                    valid=ok and guard.bad_since is None and guard.ready and 0<=now-ns<20_000_000
                    # A latched trip may only release disabled feedback for the shutdown acknowledgment.
                    can_report=valid and (not guard.fault or (guard.status=="0x00" and abs(guard.last_speed)<.1))
                    state_file=root/("enabled_ready" if guard.status=="0x40" else "disabled_ready")
                    for p in (ready,root/"enabled_ready",root/"disabled_ready"):
                        if valid and not guard.fault and p in (ready,state_file):
                            p.touch()
                            os.utime(p,ns=(ns,ns))
                        elif p.exists(): p.unlink()
                    if can_report:
                        m,s=obj["motor"],obj["motorstatus"]
                        accepted_file.write(json.dumps([ns,guard.mm,m["Position"],m["Speed"],s["Voltage"],s["Status"],m["Current"]])+"\n")
            finally:
                if SHARED:
                    fcntl.flock(file_lock,fcntl.LOCK_UN)
        return
    if sig!=b"S\x03\x02": return
    cmd=p[64:]
    if cmd==OFF:
        if pending_off is None:
            pending_off=ns
        guard.enabled=False
        guard.goal=None
        last_off=True
        return
    if guard.fault:
        if LIVE: disable(OFF)
        return
    if cmd==CURRENT and not guard.enabled: return
    if cmd==ON:
        global last_reenable, retrying, speed_at, last_pos_time, rep, leg, position_closed
        if guard.enabled or not guard.ready or guard.status!="0x00" or guard.bad_since is not None or guard.last_good is None or clock()-guard.last_good>.025:
            guard.stop("unexpected enable or stale status")
            return
        if last_temperature is None or last_temperature>55:
            guard.stop("fresh motor and driver temperatures within 55 C required")
            return
        if enabled_count==0:
            if abs(guard.mm-initial)>.65: guard.stop("unexpected initial width"); return
        else:
            if stage!="recover" or not last_off or retrying or not goals or abs(guard.mm-guard.start)>.5 or last_pos_time is None or clock()-last_pos_time<.25:
                guard.stop("unplanned recovery"); return
            retrying=True
            last_reenable=clock()
        pending_off=None
        corrected_off=False
        seen_active=False
        enabled_count+=1
        guard.enabled=True
        guard.goal=None
        return
    if not guard.enabled or guard.status!="0x40" or guard.bad_since is not None:
        guard.stop("output outside valid enabled feedback"); return
    if len(cmd)!=7 or cmd[0]!=23 or cmd[-2:]!=b"\r\n":
        guard.stop("unexpected frame in default position-only trial")
        return
    target=width(struct.unpack_from("<f",cmd,1)[0])
    if retrying and last_off:
        if abs(target-goals[-1])>.03 or clock()-last_reenable<.100:
            guard.stop("unexpected recovery target or too early after re-enable")
            return
    elif leg<len(sequence) and abs(target-sequence[leg])<.03 and (last_pos_time is None or clock()-last_pos_time>=1.999):
        leg+=1
        retrying=False
    else:
        guard.stop("target outside endurance sequence")
        return
    last_off=False
    goals.append(target)
    if SHARED:
        with (root/"wire_targets.jsonl").open("a") as log_out:
            print(json.dumps(dict(ns=ns,target=target)),file=log_out)
    last_pos_time=clock()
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
