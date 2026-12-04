"""One guarded position-speed observation using the compiled, unmodified ROS1 node."""
import collections
import json
import math
import os
from pathlib import Path
import pty
import queue
import select
import signal
import statistics
import struct
import subprocess
import sys
import threading
import time
import tty

import rospy
from data_msgs.msg import Gripper

kind = sys.argv[1]
assert kind in {"sim", "sim_reverse", "live"}
root = Path("/trial")
out = (root / (kind + ".jsonl")).open("x", buffering=1)
clock = time.monotonic
stop_bytes = bytes.fromhex("0a 00 00 00 00 0d 0a")
pending = queue.Queue()
serial_stop_fd = None

def log(event, **detail):
    print(json.dumps(dict(event=event, wall_ns=time.time_ns(), **detail)), file=out)

def cancel(signum, frame):
    raise RuntimeError("test interrupted")

signal.signal(signal.SIGTERM, cancel)
signal.signal(signal.SIGHUP, cancel)

def simulate(master):
    angle = 1.3494
    enabled = False
    buf = b""
    while True:
        if select.select([master], [], [], .006)[0]:
            buf += os.read(master, 65536)
            while b"\r\n" in buf:
                packet, buf = buf.split(b"\r\n", 1)
                if len(packet) != 5:
                    continue
                code = packet[0]
                log("sim_wire", packet=(packet+b"\r\n").hex())
                if code == 11:
                    enabled = True
                elif code == 10:
                    enabled = False
                elif code == 23 and enabled:
                    angle = struct.unpack("<f", packet[1:])[0] if kind == "sim" else 1.44
        msg = dict(motor=dict(Position=angle, Speed=0.0, Current=0),
                   motorstatus=dict(Voltage=24.2, DriverTemp=32, MotorTemp=32, BusCurrent=0,
                                    Status="0x40" if enabled else "0x00"))
        os.write(master,(json.dumps(msg,separators=(",",":"))+"\r\n").encode())

def receive(m):
    pending.put((clock(),m))

def read_frame(deadline, fresh=True):
    timeout = max(0, deadline - clock())
    try:
        rx,m = pending.get(timeout=timeout)
    except queue.Empty:
        raise RuntimeError("feedback timeout")
    mm=m.distance*1000
    log("feedback", mm=mm, rad=m.angle, velocity=m.velocity, voltage=m.voltage, status=m.status,
        current=m.effort, enabled=m.enable, error=m.error, source_ns=m.header.stamp.to_nsec())
    if fresh:
        if clock()-rx > .060 or (time.time_ns()-m.header.stamp.to_nsec())/1e9 > .100:
            raise RuntimeError("stale telemetry")
        if not all(math.isfinite(x) for x in (mm,m.velocity,m.voltage,m.angle,m.effort)) or m.error or not 21<=m.voltage<=27 or m.status not in ("0x00","0x40"):
            raise RuntimeError("invalid telemetry")
    return rx,m,mm

def publish(pub, name):
    req=Gripper()
    req.header.stamp=rospy.Time.now()
    req.enable=True
    req.distance=.075
    req.velocity=0.
    # Both messages carry the same bounded target in case enable status changes.
    pub.publish(req)
    log(name,distance_m=req.distance,velocity=req.velocity)

def oneway_stop():
    if os.write(serial_stop_fd,stop_bytes)!=len(stop_bytes):
        raise RuntimeError("disable write incomplete")
    log("disable_write_return", hex=stop_bytes.hex())

def shutdown_check():
    # Independent disable only. A repeated ROS enable=false message in the
    # already-disabled state can enter the stock driver's position branch.
    oneway_stop()
    cut=time.time_ns()
    until=clock()+1.0
    confirmed=0
    while clock()<until:
        try:
            _,m,mm=read_frame(min(until,clock()+.1),fresh=False)
        except RuntimeError:
            continue
        if m.header.stamp.to_nsec()>cut and m.status=="0x00" and not m.enable and abs(m.velocity)<.10:
            confirmed+=1
            if confirmed>=5:
                log("disabled_confirmed",mm=mm)
                return True
        else:
            confirmed=0
    oneway_stop()
    return False

def observe(pub):
    global serial_stop_fd
    # Allow the motorstatus block to populate after the initial node callback.
    started=clock()
    stable=collections.deque(maxlen=28)
    while clock()-started<4:
        rx,m,mm=read_frame(min(started+4,clock()+1),fresh=False)
        if (m.status=="0x00" and not m.enable and not m.error and 77.5<=mm<=82.
                and abs(m.velocity)<.10 and 21<=m.voltage<=27 and time.time_ns()-m.header.stamp.to_nsec()<100_000_000):
            stable.append((rx,mm))
        else:
            stable.clear()
        if len(stable)>=15 and stable[-1][0]-stable[0][0]>=.1 and max(x[1] for x in stable)-min(x[1] for x in stable)<.2:
            break
    else:
        raise RuntimeError("disabled start not confirmed")
    if pub.get_num_connections()!=1:
        raise RuntimeError("unexpected number of command subscribers")
    start_mm=statistics.median(x[1] for x in stable)
    log("start_confirmed",mm=start_mm)
    try:
        publish(pub,"enable_request")
        enable_t=clock()
        while True:
            rx,m,mm=read_frame(min(enable_t+.35,clock()+.06))
            if abs(mm-start_mm)>.6 or abs(m.velocity)>.25:
                raise RuntimeError("motion before position request")
            if m.enable and m.status=="0x40" and clock()-enable_t>=.025:
                break
            if clock()-enable_t>=.35:
                raise RuntimeError("enable timeout")
        publish(pub,"one_position_request")
        sent=clock()
        settled=[]
        while clock()-sent<2.0:
            rx,m,mm=read_frame(min(sent+2.,clock()+.06))
            if m.status!="0x40" or not m.enable:
                raise RuntimeError("drive state changed")
            if mm>start_mm+.5 or m.velocity>.20:
                raise RuntimeError("outward response")
            if mm<74.1 or abs(m.velocity)>2.0:
                raise RuntimeError("past target or high speed")
            if abs(mm-75)<=1 and abs(m.velocity)<.1:
                settled.append(rx)
                if len(settled)>=5 and rx-settled[0]>=.075:
                    log("target_settled",mm=mm)
                    return
            else:
                settled=[]
        raise RuntimeError("target not reached before deadline")
    finally:
        if not shutdown_check():
            raise RuntimeError("unconfirmed disable; local power cutoff required")

def main():
    global serial_stop_fd
    if kind=="live":
        port="/dev/ttyUSB60"
    else:
        master,slave=pty.openpty()
        tty.setraw(slave)
        port=os.ttyname(slave)
        threading.Thread(target=simulate,args=(master,),daemon=True).start()
    core=subprocess.Popen(["roscore"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    node=None
    try:
        import rosgraph
        for _ in range(100):
            if rosgraph.is_master_online():
                break
            time.sleep(.05)
        else:
            raise RuntimeError("isolated ROS master unavailable")
        rospy.init_node("one_position_test",disable_signals=True)
        pub=rospy.Publisher("/gripper/ctrl",Gripper,queue_size=1,tcp_nodelay=True)
        sub=rospy.Subscriber("/gripper/data",Gripper,receive,queue_size=32,tcp_nodelay=True)
        serial_stop_fd=os.open(port,os.O_WRONLY|os.O_NOCTTY|os.O_NONBLOCK)
        with (root/(kind+"_driver.log")).open("x") as driverlog:
            node=subprocess.Popen(["/trial/official_gripper","_mit_mode:=false","_serial_port:="+port],
                                  stdout=driverlog,stderr=driverlog)
            try:
                # Wait for ROS topic negotiation separately from the motion timer.
                end=clock()+5
                while (pub.get_num_connections()!=1 or pending.empty()) and clock()<end:
                    if node.poll() is not None:
                        raise RuntimeError("ROS node exited")
                    time.sleep(.01)
                if pending.empty():
                    raise RuntimeError("no motor reports")
                observe(pub)
                log("result",outcome="settled")
            except Exception as exc:
                log("result",outcome="aborted",reason=str(exc))
                raise
    finally:
        if node and node.poll() is None:
            node.terminate()
            try: node.wait(1)
            except subprocess.TimeoutExpired: node.kill(); node.wait()
        if serial_stop_fd is not None:
            os.close(serial_stop_fd)
        os.killpg(core.pid,signal.SIGTERM)
        try: core.wait(4)
        except subprocess.TimeoutExpired: os.killpg(core.pid,signal.SIGKILL)
        out.close()

if __name__=="__main__":
    main()
