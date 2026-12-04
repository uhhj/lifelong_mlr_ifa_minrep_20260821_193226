"""Bench-only staged observation. The ROS1 gripper driver binary stays unchanged."""
import collections
import json
import math
import os
import select
import statistics
import struct
import time
from pathlib import Path

import bench_base as b
from settling import ReverseGuard


def send(pub, event, mm):
    if pub.get_num_connections() != 1:
        raise RuntimeError("command subscriber count changed")
    m = b.Gripper()
    m.header.stamp = b.rospy.Time.now()
    m.enable = True
    m.distance = mm / 1000.0
    m.velocity = 0
    pub.publish(m)
    b.log(event, target_mm=mm, velocity=0)


def move(pub, start, goal, hold_for):
    direction = 1 if goal > start else -1
    guard=ReverseGuard()
    previous=start
    send(pub, "position_request", goal)
    t = b.clock()
    slow_since = None
    ever_settled = False
    while True:
        rx, m, mm = b.read_frame(min(t + 2.6, b.clock() + .060))
        if not m.enable or m.status != "0x40":
            raise RuntimeError("drive state changed")
        reverse=guard.trips(start,goal,previous,mm,m.velocity)
        previous=mm
        if direction * (mm - start) < -.5 or reverse:
            raise RuntimeError("reverse response")
        if abs(m.velocity) > 2.0:
            raise RuntimeError("speed exceeded existing 2 rad/s bench guard")
        if direction * (mm - goal) > .9:
            raise RuntimeError("overshoot exceeded existing 0.9 mm bench guard")
        if abs(mm - goal) <= 1 and abs(m.velocity) < .1:
            if slow_since is None:
                slow_since = rx
            if rx - slow_since >= .075:
                if not ever_settled:
                    b.log("target_settled", target_mm=goal, mm=mm)
                    ever_settled = True
                if rx - t >= hold_for:
                    return mm
        else:
            slow_since = None
            if ever_settled and abs(mm-goal) > 1:
                raise RuntimeError("left settled target")
        if rx - t >= 2.5 or (rx-t >= 2 and not ever_settled):
            raise RuntimeError("settling timeout")


def observe(pub):
    config = json.loads(Path("/trial/sequence.json").read_text())
    expected = config["start_mm"]
    goals = config["goals_mm"]
    assert goals and all(35 <= v <= 78 for v in [expected]+goals)
    stable = collections.deque(maxlen=28)
    end = b.clock() + 4
    while b.clock() < end:
        rx, m, mm = b.read_frame(min(end, b.clock()+1), fresh=False)
        if (not m.enable and not m.error and m.status=="0x00" and abs(mm-expected)<=.6
                and abs(m.velocity)<.1 and 21<=m.voltage<=27 and
                0 <= time.time_ns()-m.header.stamp.to_nsec()<100_000_000):
            stable.append((rx,mm))
        else:
            stable.clear()
        if len(stable)>=15 and rx-stable[0][0]>=.1 and max(x[1] for x in stable)-min(x[1] for x in stable)<.2:
            break
    else:
        raise RuntimeError("disabled start not confirmed")
    start = statistics.median(x[1] for x in stable)
    b.log("start_confirmed", mm=start)
    try:
        send(pub,"enable_request",start)
        sent = b.clock()
        while True:
            rx, m, mm = b.read_frame(min(sent+.35,b.clock()+.06))
            if abs(mm-start)>.6 or abs(m.velocity)>.25:
                raise RuntimeError("motion before position request")
            if m.enable and m.status=="0x40" and rx-sent>=.025:
                break
            if b.clock()-sent>=.35:
                raise RuntimeError("enable timeout")
        for i, goal in enumerate(goals):
            start = move(pub, start, goal, 2.0 if b.kind=="live" and i+1<len(goals) else .15)
    finally:
        if not b.shutdown_check():
            raise RuntimeError("unconfirmed disable; local power cutoff required")


def simulate(master):
    cfg = json.loads(Path("/trial/sequence.json").read_text())
    # Invert the SDK geometry for the fake fixture's initial and fault poses.
    def angle_for(mm):
        def finger(a):
            r = math.radians(180-43.99)-a
            return 1000*(math.sqrt(.058**2-(.0325*math.sin(r)-.01456)**2)+.0325*math.cos(r))
        lo,hi=0.0,1.9
        for _ in range(40):
            mid=(lo+hi)/2
            if 2*(finger(mid)-finger(0))<mm: lo=mid
            else: hi=mid
        return (lo+hi)/2
    initial=cfg["start_mm"]
    angle=angle_for(initial)
    enabled=False
    desired=angle
    sample_at=time.monotonic()
    buf=b""
    while True:
        if select.select([master],[],[],.006)[0]:
            buf+=os.read(master,65536)
            while b"\r\n" in buf:
                p,buf=buf.split(b"\r\n",1)
                if len(p)!=5: continue
                b.log("sim_wire",packet=(p+b"\r\n").hex())
                if p[0]==11: enabled=True
                elif p[0]==10: enabled=False
                elif p[0]==23 and enabled:
                    desired=struct.unpack("<f",p[1:])[0]
                    if b.kind!="sim":
                        angle=desired
                    if b.kind=="sim_zero":
                        angle=0.0
                    elif b.kind=="sim_timeout":
                        time.sleep(.045)
                    elif b.kind=="sim_reverse":
                        angle=angle_for(initial+(-2 if cfg["goals_mm"][0]>initial else 2))
        now=time.monotonic()
        dt=min(.020,now-sample_at)
        sample_at=now
        speed=0.
        if enabled and b.kind=="sim" and dt>0:
            travel=max(-1.6*dt,min(1.6*dt,desired-angle))
            angle+=travel
            speed=travel/dt
        msg=dict(motor=dict(Position=angle, Speed=speed,Current=0),
                 motorstatus=dict(Voltage=24.2,DriverTemp=32,MotorTemp=32,BusCurrent=0,
                                  Status="0x40" if enabled else "0x00"))
        os.write(master,(json.dumps(msg,separators=(",",":"))+"\r\n").encode())


b.observe=observe
b.simulate=simulate
b.main()
