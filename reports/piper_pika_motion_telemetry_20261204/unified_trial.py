"""Split-speed and bounded, empty-bench recovery trials on the isolated ROS master."""
import json
import os
from pathlib import Path
import statistics
import struct
import time
from std_srvs.srv import Trigger
import common as c

b=c.b
ROOT=Path("/trial")
cfg=json.loads((ROOT/"trial.json").read_text())
stage=cfg["stage"]
simulation=b.kind=="sim"
captures=[]
forced=False
last_ros_enabled_ns=0

def guard_ready():
    if not simulation and ((ROOT/"guard_stop").exists() or not 0<=time.time()-(ROOT/"guard_ready").stat().st_mtime<.025):
        raise RuntimeError("independent monitor stopped or feedback stale")

def drive_frame(deadline):
    rx,m,mm=c.sample(deadline)
    if not m.enable or m.status!="0x40":
        raise RuntimeError("enabled drive feedback missing")
    return rx,m,mm

def wait_still(start, duration):
    end=b.clock()+duration
    while b.clock()<end:
        _,m,mm=drive_frame(end+.05)
        if abs(mm-start)>.45 or abs(m.velocity)>.20:
            raise RuntimeError("unexpected motion while waiting")

def enable_at_rest(pub, start):
    since = time.time_ns()
    c.enable(pub,start)
    wait_still(start,.105)
    until = b.clock()+.25
    while True:
        now = time.time_ns()
        if since < last_ros_enabled_ns <= now and now-last_ros_enabled_ns < 25_000_000:
            b.log("driver_enable_observed",ros_stamp_ns=last_ros_enabled_ns)
            return
        if b.clock() >= until:
            raise RuntimeError("official driver did not report enabled at rest")
        wait_still(start,.012)

def speed_only(start):
    guard_ready()
    response=b.rospy.ServiceProxy("/bench/pika_speed_only",Trigger)()
    if not response.success: raise RuntimeError("speed-only write refused")
    b.log("speed_return",speed=.2)
    wait_still(start,.075)

def move(pub,start,target,timeout_if_silent,earliest_next):
    global forced
    requested_ns=time.time_ns()
    c.event(pub,target,0,"position_request")
    t0=b.clock()
    baseline=start
    direction=1 if target>start else -1
    still=True
    previous=start
    stable=None
    reverse=c.ReverseGuard()
    while b.clock()-t0<10:
        rx,m,mm=drive_frame(min(t0+10,b.clock()+.08))
        if abs(m.velocity)>2 or direction*(mm-start)<-.5 or reverse.trips(start,target,previous,mm,m.velocity) or direction*(mm-target)>.9:
            raise RuntimeError("speed, direction or overshoot protection")
        previous=mm
        still=still and abs(mm-baseline)<=.5 and m.velocity==0
        if still and rx-t0>=timeout_if_silent:
            path=ROOT/"wire_targets.jsonl"
            seen=[json.loads(s) for s in path.read_bytes().splitlines()] if path.exists() else []
            if not seen or abs(seen[-1]["target"]-target)>.03 or seen[-1]["ns"]<requested_ns:
                raise RuntimeError("no matching USB target observed; recovery withheld")
            b.log("silent_target",target_mm=target,at_mm=mm,age_ms=1000*(rx-t0))
            return None
        if abs(mm-target)<=1 and abs(m.velocity)<.10:
            if stable is None: stable=rx
            if rx-stable>=.075 and rx-t0>=earliest_next:
                b.log("target_settled",target_mm=target,mm=mm)
                return mm
        else: stable=None
    raise RuntimeError("motion started but failed to settle")

def watch(pub):
    start=c.disabled_start(cfg["start_mm"],.65)
    b.log("start_confirmed",mm=start)
    step_period=.20 if simulation else 2.0
    try:
        enable_at_rest(pub,start)
        goals=[66.]+[35.,66.]*20
        for i,target in enumerate(goals):
            if i==0 and abs(start-target)<=.6: continue
            b.log("endurance_leg",index=i,target_mm=target)
            result=move(pub,start,target,.250,step_period)
            if result is None:
                if not b.shutdown_check(): raise RuntimeError("no disabled acknowledgment")
                held=c.disabled_start(start,.5)
                enable_at_rest(pub,held)
                b.log("one_recovery",index=i,target_mm=target)
                result=move(pub,held,target,.250,step_period)
                b.log("recovery_outcome",index=i,responded=result is not None)
                if result is None: raise RuntimeError("target silent after single recovery")
            start=result
        b.log("endurance_completed",cycles=20)
    finally:
        if not b.shutdown_check(): raise RuntimeError("final disable not confirmed")

def sim(master):
    import math, select
    import wire_guard as monitor
    def packet(sig,data):
        p=bytearray(64)
        p[8:11]=sig
        monitor.packet(time.time_ns(),bytes(p)+data)
    actual=goal=1.1515 if cfg["fault"]=="both" else 1.29333
    enabled=False
    buf=bytearray()
    missed=False
    npos=0
    while True:
        if select.select([master],[],[],.003)[0]:
            buf.extend(os.read(master,16384))
            while len(buf)>=7:
                size=11 if buf[0]==13 else 7
                if len(buf)<size: break
                p=bytes(buf[:size]); del buf[:size]
                assert p[-2:]==b"\r\n"
                if p[0]!=50:
                    captures.append((b.clock(),p))
                    packet(b"S\x03\x02",p)
                if p[0]==11: enabled=True; goal=actual
                if p[0]==10: enabled=False; goal=actual
                if p[0]==23:
                    value=struct.unpack_from("<f",p,1)[0]
                    # In recovery fixtures only the first target (or first two attempts) stays still.
                    npos+=1
                    if cfg["fault"]=="one" and npos==1: continue
                    if cfg["fault"]=="both" and npos<=2: continue
                    goal=value
        delta=max(-.016,min(.016,goal-actual)) if enabled else 0
        actual+=delta
        v=math.copysign(.9,delta) if delta else 0.
        obj={"motor":{"Position":round(actual,5),"Speed":v,"Current":0},"motorstatus":{"Voltage":24.2,"DriverTemp":30,"MotorTemp":24,"BusCurrent":0,"Status":"0x40" if enabled else "0x00"}}
        line=(json.dumps(obj,separators=(",",":"))+"\r\n").encode()
        packet(b"C\x03\x82",line)
        os.write(master,line)
        time.sleep(.002)

from accepted import Reader
reader=Reader(ROOT,b.log)
b.read_frame=reader.sample
# Only the enable acknowledgment is used as an additional startup check.
# Motion decisions and write permits still require independently accepted USB feedback.
def node_alive(message):
    global last_ros_enabled_ns
    if message.enable and message.status=="0x40":
        last_ros_enabled_ns=message.header.stamp.to_nsec()
    if b.pending.empty(): b.pending.put(True)
b.receive=node_alive
b.observe=watch
b.simulate=sim
try:
    b.main()
finally:
    if simulation:
        (ROOT/"sim_wire.json").write_text(json.dumps([(t,p.hex()) for t,p in captures]))
