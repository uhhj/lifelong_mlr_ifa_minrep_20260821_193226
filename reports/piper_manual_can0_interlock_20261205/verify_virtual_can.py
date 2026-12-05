"""Exercise the actual manual Qt widgets and PiPER SDK in a private vcan namespace."""
from collections import Counter
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

POSE_MDEG = (0, 53350, -41260, 0, 69900, 0)
IDS = {0x150, 0x151, 0x155, 0x156, 0x157, 0x471}


class VirtualArm:
    def __init__(self, start):
        self.frames = []
        self.measured = list(start)
        self.target = None
        self.pending = []
        self.t0 = time.monotonic_ns()
        self.done = threading.Event()
        self.drive_code = 0x40
        self.feedback = True
        self.error = None
        self.packet = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.htons(3))
        self.packet.bind(("vcan0", 0))
        self.packet.settimeout(.006)
        self.can = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        self.can.bind(("vcan0",))
        self.worker = threading.Thread(target=self.run, daemon=True)

    def __enter__(self):
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.done.set()
        self.worker.join(2)
        self.can.close()
        self.packet.close()
        assert not self.worker.is_alive() and self.error is None, self.error

    def send_feedback(self, cid, raw):
        self.can.send(struct.pack("=IB3x8s", cid, 8, raw))

    def run(self):
        due = time.monotonic()
        try:
            while not self.done.is_set():
                try:
                    frame, addr = self.packet.recvfrom(32)
                except socket.timeout:
                    frame = b""
                if frame and addr[2] == 4:
                    cid, size, data = struct.unpack("=IB3x8s", frame[:16])
                    if cid in IDS and size == 8:
                        self.frames.append((time.monotonic_ns()-self.t0,cid,data.hex()))
                        if cid == 0x155:
                            self.pending = list(struct.unpack(">ii", data))
                        elif cid in (0x156,0x157):
                            self.pending.extend(struct.unpack(">ii", data))
                            if cid == 0x157 and len(self.pending) == 6:
                                self.target = self.pending.copy()
                if time.monotonic() >= due:
                    due = time.monotonic() + .016
                    if self.feedback:
                        if self.target is not None:
                            self.measured = [q + max(-500,min(500,target-q))
                                             for q,target in zip(self.measured,self.target)]
                        for index,cid in enumerate((0x2a5,0x2a6,0x2a7)):
                            self.send_feedback(cid, struct.pack(">ii", *self.measured[2*index:2*index+2]))
                        for cid in range(0x261,0x267):
                            self.send_feedback(cid, struct.pack(">HhbBH", 230,34,30,self.drive_code,0))
        except OSError as exc:
            self.error = repr(exc)


def decode(frames, start):
    previous = list(start)
    point = []
    groups = []
    modes = []
    for ns,cid,data in frames:
        raw=bytes.fromhex(data)
        if cid==0x151:
            modes.append(dict(t_s=ns/1e9,speed_pct=raw[2],data=data))
        elif cid in (0x155,0x156,0x157):
            if cid==0x155:
                point=[]
            point.extend(struct.unpack(">ii", raw))
            if cid==0x157:
                assert len(point)==6
                step=max(abs(a-b) for a,b in zip(point,previous))
                groups.append(dict(t_s=ns/1e9,target_mdeg=point,step_mdeg=step))
                previous=point
    return groups,modes


def exercise(ui, output, number, idle):
    assert {name for _,name in socket.if_nameindex()}=={"lo","vcan0"},socket.if_nameindex()
    os.environ["QT_QPA_PLATFORM"]="offscreen"
    sys.path.insert(0,str(ui))
    from PyQt5.QtWidgets import QApplication
    from PyQt5.QtTest import QTest
    from piper_sdk import C_PiperInterface_V3
    from scripts.joint_control_window import JointControlWindow

    app=QApplication([])
    start=POSE_MDEG if number==0 else (0,)*6
    with VirtualArm(start) as plant:
        arm=C_PiperInterface_V3("vcan0",judge_flag=False)
        arm.ConnectPort(piper_init=False)
        try:
            deadline=time.monotonic()+2
            while not arm.GetArmLowSpdInfoMsgs().motor_6.foc_status_code or not arm.GetArmJointMsgs().time_stamp:
                assert time.monotonic()<deadline
                QTest.qWait(20)
            window=JointControlWindow(arm)
            window.show()
            QTest.qWait(80)
            assert plant.frames==[]
            if number==0:
                assert window.sliders[4].value()==1220
                window.sliders[0].setValue(10)
                QTest.qWait(180)
                groups,modes=decode(plant.frames,start)
                assert groups and all(g["target_mdeg"][1:]==list(start[1:]) for g in groups)
                for _ in range(10):
                    if not window.timer.isActive():
                        break
                    QTest.qWait(50)
                plant.drive_code=0xa4
                QTest.qWait(100)
                before_fault=len(plant.frames)
                window.sliders[0].setValue(30)
                QTest.qWait(200)
                assert len(plant.frames)==before_fault and not window.timer.isActive()
                assert all(not slider.isEnabled() for slider in window.sliders)
                outcome=dict(first_group=groups[0],fault_rejection=True,axes_preserved=True)
            else:
                for axis, target in enumerate(POSE_MDEG):
                    desired=round(math.radians(target/1000)*1000)
                    slider=window.sliders[axis]
                    if slider.value()==desired:
                        continue
                    while slider.value()!=desired:
                        current=slider.value()
                        slider.setValue(current+max(-9,min(9,desired-current)))
                        QTest.qWait(42)
                    deadline=time.monotonic()+4
                    while window.timer.isActive():
                        assert time.monotonic()<deadline, window.motion_status.text()
                        QTest.qWait(25)
                groups,modes=decode(plant.frames,start)
                assert groups and len(groups)==len(modes)
                assert all(abs(a-b)<35 for a,b in zip(groups[-1]["target_mdeg"],POSE_MDEG))
                before_idle=len(plant.frames)
                left=round(idle*1000)
                while left > 0:
                    wait=min(left,5000)
                    QTest.qWait(wait)
                    left-=wait
                    print(f"run {number}: {left / 1000:.0f} s of idle observation remaining",flush=True)
                assert len(plant.frames)==before_idle
                outcome=dict(last_group=groups[-1],idle_s=idle,idle_frames=len(plant.frames)-before_idle)
            window.close()
            QTest.qWait(50)
            assert all(mode["speed_pct"]==1 for mode in modes)
            assert max(group["step_mdeg"] for group in groups)<=500
            types=Counter(f"0x{cid:x}" for _,cid,_ in plant.frames)
            assert set(types)<={"0x151","0x155","0x156","0x157"}
            outcome.update(run=number,frames_by_id=types,target_groups=groups,speed_modes=modes,
                           raw_can_frames=plant.frames,
                           max_target_step_deg=max(g["step_mdeg"] for g in groups)/1000,
                           physical_interface_present=False)
            output.write_text(json.dumps(outcome,indent=2)+"\n",encoding="utf-8")
            print(json.dumps({k:v for k,v in outcome.items()
                              if k not in ("target_groups","speed_modes","raw_can_frames")}))
        finally:
            arm.DisconnectPort()


def lock_check(work,output):
    sys.path.insert(0,str(work))
    from can0_owner import ControlBusy, LOCK_NAME, acquire, reject_legacy_controllers
    child_script = """
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from can0_owner import ControlBusy,acquire
try:
    with acquire(Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else None):
        print('owned',flush=True)
        if len(sys.argv)>3: sys.stdin.readline()
except ControlBusy:
    print('busy',flush=True)
"""
    with tempfile.TemporaryDirectory() as directory:
        path=Path(directory)/LOCK_NAME
        args=[sys.executable,"-c",child_script,str(work),str(path)]
        with acquire(path):
            assert subprocess.check_output(args,text=True).strip()=="busy"
        assert subprocess.check_output(args,text=True).strip()=="owned"
        project=Path(directory)
        old=project/"official_ui_teleop_v1"/"piper_ui.py"
        old.parent.mkdir()
        old.write_text("print('running',flush=True); input()\n",encoding="utf-8")
        legacy=subprocess.Popen([sys.executable,str(old)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        try:
            assert legacy.stdout.readline().strip()=="running"
            with acquire(path) as owner:
                try:
                    reject_legacy_controllers(project,owner)
                except ControlBusy as exc:
                    assert str(legacy.pid) in str(exc)
                else:
                    raise AssertionError("Old unlocked controller was accepted")
        finally:
            legacy.communicate("\n",timeout=3)
        with acquire(path) as owner:
            reject_legacy_controllers(project,owner)
        with acquire(path) as desktop:
            fd=desktop.fileno()
            child=subprocess.Popen([*args,str(fd)],pass_fds=(fd,),stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE,text=True)
            assert child.stdout.readline().strip()=="owned"
        try:
            assert subprocess.check_output(args,text=True).strip()=="busy"
        finally:
            child.communicate("\n",timeout=3)
        assert subprocess.check_output(args,text=True).strip()=="owned"
    result=dict(two_process_exclusion=True,legacy_controller_rejected=True,
                inheritance_persists_after_desktop_exit=True,
                release_after_guard_exit=True)
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))


if __name__=="__main__":
    if sys.argv[1]=="lock":
        lock_check(Path(sys.argv[2]).resolve(),Path(sys.argv[3]))
    else:
        exercise(Path(sys.argv[1]).resolve(),Path(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]))
