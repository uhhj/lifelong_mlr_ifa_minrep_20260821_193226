"""Exercise the pinned ROS node on a gripper fixture or an isolated virtual endpoint."""
import collections
import json
import math
import os
from pathlib import Path
import select
import statistics
import struct
import time

import official_observer as b
from settling import ReverseGuard

ROOT = Path("/trial")
WARMUP_MM = 70.0
GOALS = [WARMUP_MM] + [35., 66.] * 20
WIRE = []
SIMULATED_BAD = []


def event(pub, target, speed, label):
    if pub.get_num_connections() != 1:
        raise RuntimeError("unexpected command subscriber count")
    if b.kind == "live":
        if (ROOT/"guard_stop").exists():
            raise RuntimeError("independent guard stopped")
        stamp = (ROOT/"guard_ready").stat().st_mtime
        if not 0 <= time.time()-stamp < .030:
            raise RuntimeError("independent guard has no fresh valid feedback")
    msg = b.Gripper()
    msg.header.stamp = b.rospy.Time.now()
    msg.distance = target/1000.
    msg.enable = True
    msg.velocity = speed
    pub.publish(msg)
    b.log(label, target_mm=target, velocity=speed)


def sample(deadline, fresh=True):
    if b.kind=="live" and (ROOT/"guard_stop").exists():
        raise RuntimeError("independent guard stopped")
    return b.read_frame(deadline, fresh)


def disabled_start(expected, tolerance):
    window = collections.deque(maxlen=40)
    end = b.clock()+3
    while b.clock()<end:
        rx,m,mm = sample(min(end,b.clock()+.3), False)
        if (m.status=="0x00" and not m.enable and not m.error and
                21<=m.voltage<=27 and abs(m.velocity)<.10 and abs(mm-expected)<=tolerance
                and 0<=time.time_ns()-m.header.stamp.to_nsec()<100_000_000):
            window.append((rx,mm))
        else:
            window.clear()
        if len(window)>=15 and window[-1][0]-window[0][0]>=.10 and max(x[1] for x in window)-min(x[1] for x in window)<=.25:
            return statistics.median(x[1] for x in window)
    raise RuntimeError("fresh disabled starting width not confirmed")


def enable(pub, start):
    event(pub,start,0,"enable_request")
    sent = b.clock()
    while b.clock()-sent<.35:
        rx,m,mm=sample(min(sent+.35,b.clock()+.06))
        if abs(mm-start)>.6 or abs(m.velocity)>.25:
            raise RuntimeError("motion during enable")
        if m.enable and m.status=="0x40" and rx-sent>=.025:
            return
    raise RuntimeError("enable confirmation timeout")


class NoResponse(Exception):
    pass


def move(pub, start, target, speed=0):
    event(pub,target,speed,"position_request")
    sent=b.clock()
    previous=start
    still=True
    stable_since=None
    reverse=ReverseGuard()
    direction=1 if target>start else -1
    while b.clock()-sent<10:
        rx,m,mm=sample(min(sent+10,b.clock()+.06))
        if not m.enable or m.status!="0x40":
            raise RuntimeError("drive state changed")
        if abs(m.velocity)>2 or direction*(mm-start)<-.5 or reverse.trips(start,target,previous,mm,m.velocity):
            raise RuntimeError("overspeed or reverse")
        if direction*(mm-target)>.9:
            raise RuntimeError("overshoot")
        previous=mm
        still = still and abs(mm-start)<=.5 and abs(m.velocity)<.10
        if still and rx-sent>=2.0:
            raise NoResponse()
        if abs(mm-target)<=1 and abs(m.velocity)<.1:
            if stable_since is None:
                stable_since=rx
            if rx-stable_since>=.075 and rx-sent>=(1.5 if b.kind=="live" else .1):
                b.log("target_settled",target_mm=target,mm=mm)
                return mm
        else:
            stable_since=None
    raise RuntimeError("motion failed to settle within ten seconds")


def observe(pub):
    start=disabled_start(75,2)
    if b.kind=="sim":
        # Repeated malformed motor objects between valid disabled frames. A stock
        # parser would publish zero; the repaired node must drop the entire object.
        (ROOT/"inject_bad").touch()
        end=b.clock()+.35
        while b.clock()<end:
            _,m,mm=sample(end+.2,False)
            if abs(mm-start)>1 or m.angle==0:
                raise RuntimeError("malformed position became a ROS sample")
    b.log("start_confirmed", mm=start)
    try:
        enable(pub,start)
        for step,target in enumerate(GOALS):
            try:
                start=move(pub,start,target,.2 if step==0 else 0)
            except NoResponse:
                b.log("no_response", target_mm=target)
                if not b.shutdown_check():
                    raise RuntimeError("unconfirmed disable")
                stable=disabled_start(start,.5)
                enable(pub,stable)
                try:
                    move(pub,stable,target)
                except NoResponse:
                    b.log("retry_after_reenable", responded=False)
                else:
                    b.log("retry_after_reenable", responded=True)
                raise RuntimeError("silent non-response disqualifies this run")
    finally:
        if not b.shutdown_check():
            raise RuntimeError("unconfirmed disable")


def side(a):
    t=math.radians(136.01)-a
    return math.sqrt(.058**2-(.0325*math.sin(t)-.01456)**2)+.0325*math.cos(t)


def simulate(master):
    left,right=0.,1.67
    for _ in range(32):
        mid=(left+right)/2
        if 2000*(side(mid)-side(0))<75: left=mid
        else: right=mid
    actual=goal=(left+right)/2
    enabled=False
    buf=bytearray()
    while True:
        if select.select([master],[],[],.004)[0]:
            buf.extend(os.read(master,8192))
            while len(buf)>=7:
                n=11 if buf[0]==13 else 7
                if len(buf)<n: break
                p=bytes(buf[:n]); del buf[:n]
                assert p[-2:]==b"\r\n"
                if p[0]!=50:
                    WIRE.append(p)
                if p[0]==11: enabled=True
                if p[0]==10: enabled=False
                if p[0]==23: goal=struct.unpack_from("<f",p,1)[0]
        delta=max(-.012,min(.012,goal-actual)) if enabled else 0.
        actual+=delta
        bad=(ROOT/"inject_bad").exists() and len(SIMULATED_BAD)<8
        key="PPosition" if bad else "Position"
        if bad: SIMULATED_BAD.append(time.monotonic())
        obj={"motor":{key:round(actual,5),"Speed":math.copysign(.8,delta) if delta else 0.,"Current":0},
             "motorstatus":{"Voltage":24.2,"DriverTemp":30,"MotorTemp":24,"BusCurrent":0,"Status":"0x40" if enabled else "0x00"}}
        os.write(master,(json.dumps(obj,separators=(",",":"))+"\r\n").encode())
        time.sleep(.002)


b.observe=observe
b.simulate=simulate
b.main()
if b.kind=="sim":
    assert [p[0] for p in WIRE]==[15,11,13]+[23]*len(GOALS)+[10]
    assert WIRE[2]==struct.pack("<Bff2s",13,.2,.2,b"\r\n") and len(SIMULATED_BAD)==8
    result={"simulated_cycles":20,"position_writes":len(GOALS),"velocity_packet":WIRE[2].hex(),
            "mit_writes":0,"injected_bad_fields":len(SIMULATED_BAD),"false_zero":False}
    (ROOT/"sim_summary.json").write_text(json.dumps(result)+"\n")
