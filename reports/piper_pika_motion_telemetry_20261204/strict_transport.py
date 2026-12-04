"""Private bench USB boundary. Forward the stock driver's position bytes unchanged."""
import json
import math
import os
import re
import select
import struct
import threading
import time
from collections import Counter
from dataclasses import dataclass
from settling import ReverseGuard
from retry_guard import NoMotionRetry

START = re.compile(rb'\{\s*"motor"\s*:\s*\{')
OFF = bytes.fromhex("0a000000000d0a")
ON = bytes.fromhex("0b000000000d0a")
CURRENT = bytes.fromhex("0f0000803f0d0a")
IDLE_LED = bytes.fromhex("32000000000d0a")

@dataclass(frozen=True)
class BadFrame:
    kind: str
    detail: str = ""
    decoded: object = None


def impossible_fields(obj, previous_status):
    """Identify corrupt telemetry fields, leaving independent fault evidence available."""
    if not isinstance(obj, dict):
        return {}
    motor, status = obj.get("motor"), obj.get("motorstatus")
    excluded = {}
    for group, fields, names in (
        ("motor", motor, ("Position", "Speed", "Current")),
        ("motorstatus", status, ("Voltage", "BusCurrent", "DriverTemp", "MotorTemp")),
    ):
        if not isinstance(fields, dict):
            continue
        for name in names:
            value = fields.get(name)
            if isinstance(value, float) and not math.isfinite(value):
                excluded.setdefault(group, set()).add(name)
    if isinstance(motor, dict):
        angle, current = motor.get("Position"), motor.get("Current")
        if type(angle) in (int, float) and not -.5 <= angle <= 3.0:
            excluded.setdefault("motor", set()).add("Position")
        if type(current) in (int, float) and abs(current) > 10_000:
            excluded.setdefault("motor", set()).add("Current")
    if isinstance(status, dict) and previous_status and status.get("Voltage") == 2.0:
        # Match the captured word shift, including BOTH adjacent temperature fields.
        # A real low supply or a fault status alone must retain its immediate trip.
        high_word = struct.unpack("<II", struct.pack("<d", previous_status["Voltage"]))[1]
        if (21 <= previous_status["Voltage"] <= 27
                and status.get("DriverTemp") == high_word
                and status.get("MotorTemp") == previous_status["DriverTemp"]
                and isinstance(status.get("Status"), str)
                and status["Status"].lower() == hex(int(previous_status["MotorTemp"]))):
            excluded.setdefault("motorstatus", set()).update(("Voltage", "DriverTemp", "MotorTemp", "Status"))
    return excluded


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate field")
    return result


def motor_events(buf):
    """Separate USB chunks from logical reports. A new motor header ends a broken report."""
    while True:
        first = START.search(buf)
        if first is None:
            if len(buf)>1024:
                del buf[:-32]
                yield BadFrame("unframed_bytes")
            return
        if first.start():
            if bytes(buf[:first.start()]).strip():
                yield BadFrame("unframed_bytes")
            del buf[:first.start()]
            first = START.match(buf)
        nxt=START.search(buf,first.end())
        boundary=nxt.start() if nxt else len(buf)
        part=bytes(buf[:boundary]).rstrip()
        if not nxt and not part.endswith(b"}"):
            return
        try:
            obj=json.loads(part,object_pairs_hook=unique)
        except (ValueError,UnicodeError):
            if not nxt:
                if len(buf)<1024:
                    return
                buf.clear()
            else:
                del buf[:boundary]
            yield BadFrame("truncated_or_invalid_json")
            continue
        del buf[:boundary]
        try:
            mot,stat=obj["motor"],obj["motorstatus"]
            vals=[mot[k] for k in ("Position","Speed","Current")]
            vals.extend(stat[k] for k in ("Voltage","DriverTemp","MotorTemp","BusCurrent"))
            if not all(type(x) in (int,float) and math.isfinite(x) for x in vals):
                raise ValueError("invalid numeric field")
            if not isinstance(stat["Status"],str):
                raise ValueError("invalid status field")
        except KeyError as exc:
            motor_keys = obj.get("motor") if isinstance(obj,dict) else None
            kind = "misspelled_Position" if isinstance(motor_keys,dict) and "PPosition" in motor_keys and exc.args==("Position",) else "missing_field"
            yield BadFrame(kind, str(exc), obj)
            continue
        except (ValueError,TypeError) as exc:
            yield BadFrame("invalid_field", str(exc), obj)
            continue
        yield obj


def width(rad):
    def side(v):
        a=math.radians(180-43.99)-v
        return 1000*(math.sqrt(.058**2-(.0325*math.sin(a)-.01456)**2)+.0325*math.cos(a))
    return 2*(side(rad)-side(0))


class Boundary:
    def __init__(self, write, record, clock=time.monotonic):
        self.write,self.record,self.clock=write,record,clock
        self.last_good=None
        self.bad_since=None
        self.enabled=False
        self.fault=None
        self.goal=None
        self.start=None
        self.mm=None
        self.status=None
        self.ready=False
        self.last_speed=None
        self.bad_counts=Counter()
        self.deferred_position=None
        self.reverse_guard=ReverseGuard()
        self.entered_goal_band=False
        self.retry=NoMotionRetry()
        self.jump_reference=None
        self.last_valid_status=None

    def stop(self,reason):
        self.deferred_position=None
        if self.fault is None:
            self.fault=reason
            self.write(OFF)
            self.record("strict_stop",reason=reason)
        self.enabled=False

    def tick(self):
        if self.enabled and (self.last_good is None or self.clock()-self.last_good>=.025):
            self.stop("25 ms without a fresh complete report")

    def reject(self,kind,detail=""):
        self.retry.quiet_since=None
        self.bad_counts[kind]+=1
        self.record("bad_motor_report",kind=kind,detail=detail,count=self.bad_counts[kind])
        if self.bad_since is not None and self.enabled:
            self.stop("consecutive invalid motor reports")
        if self.bad_since is None:
            self.bad_since=self.clock()
            self.record("strict_hold",kind=kind)
        return False

    def check_partial(self,obj):
        if not self.enabled or not isinstance(obj,dict):
            return
        mot=obj.get("motor")
        stat=obj.get("motorstatus")
        def number(data,key):
            v=data.get(key) if isinstance(data,dict) else None
            return v if type(v) in (int,float) and math.isfinite(v) else None
        speed=number(mot,"Speed")
        volts=number(stat,"Voltage")
        status=stat.get("Status") if isinstance(stat,dict) else None
        if (volts is not None and not 21<=volts<=27) or (status is not None and
                (status not in ("0x00","0x40") or (self.goal is not None and status!="0x40"))):
            self.stop("abnormal drive in incomplete report")
        if speed is not None and abs(speed)>2.0:
            self.stop("speed exceeded 2 rad/s")
        if self.goal is not None:
            direction=1 if self.goal>self.start else -1
            if speed is not None and direction*speed<-.20:
                self.stop("reverse response")
            angle=number(mot,"Position")
            if angle is not None and 0<=angle<=1.67:
                mm=width(angle)
                if direction*(mm-self.start)<-.5 or (self.mm is not None and direction*(mm-self.mm)<-.5):
                    self.stop("reverse response")
                elif direction*(mm-self.goal)>.9:
                    self.stop("valid position beyond 0.9 mm overshoot guard")

    def low_speed_jump(self, measured, speed):
        return (self.mm is not None and self.last_speed is not None
                and abs(measured-self.mm)>10 and abs(speed)<.2 and abs(self.last_speed)<.2)

    def accept(self,obj):
        self.tick()
        decoded = obj.decoded if isinstance(obj, BadFrame) else obj
        excluded = impossible_fields(decoded, self.last_valid_status)
        if excluded:
            remaining = dict(decoded)
            for group, fields in excluded.items():
                remaining[group] = {key: value for key, value in decoded[group].items() if key not in fields}
            m = remaining.get("motor", {})
            angle, speed = m.get("Position"), m.get("Speed")
            if (self.enabled and self.goal is not None and type(angle) in (int, float)
                    and 0 <= angle <= 1.67 and type(speed) in (int, float)
                    and self.low_speed_jump(width(angle), speed)):
                self.jump_reference = self.mm
                remaining["motor"] = {k: v for k, v in m.items() if k != "Position"}
            self.check_partial(remaining)
            return self.reject("physically_impossible_fields", ", ".join(
                group + "." + key for group, names in excluded.items() for key in sorted(names)))
        if isinstance(obj,BadFrame):
            self.check_partial(obj.decoded)
            return self.reject(obj.kind,obj.detail)
        if obj is None:
            return self.reject("invalid_motor_report")
        m,s=obj["motor"],obj["motorstatus"]
        rad,speed=m["Position"],m["Speed"]
        drive_ok=s["Status"] in ("0x00","0x40") and 21<=s["Voltage"]<=27
        active_drive_ok=drive_ok and (self.goal is None or s["Status"]=="0x40")
        if not 0<=rad<=1.67:
            # Angle cannot be converted to finger spacing. Preserve the last
            # good position and do not use a corrupt angle as a new reference.
            if self.enabled and (not active_drive_ok or speed!=0 or self.last_speed!=0):
                self.stop("out-of-range angle with motion or abnormal drive")
            return self.reject("angle_out_of_range",f"angle={rad}, speed={speed}")
        measured=width(rad)
        if self.enabled and self.goal is not None and active_drive_ok and self.mm is not None:
            if self.low_speed_jump(measured, speed):
                # Never use the disputed measurement as a new baseline or forward it to ROS.
                self.jump_reference=self.mm
                return self.reject("low_speed_position_jump",f"last_mm={self.mm}, new_mm={measured}")
            if self.jump_reference is not None and abs(measured-self.jump_reference)>1.5:
                self.stop("jump review did not return to the last valid width")
                return False
        recovery_ref=self.mm if self.bad_since is not None else None
        previous_mm=self.mm
        self.mm=measured
        self.status=s["Status"]
        self.ready=drive_ok
        if self.enabled:
            if not self.ready:
                self.stop("drive state, voltage or encoder range")
            elif abs(speed)>2.0:
                self.stop("speed exceeded 2 rad/s")
            elif self.goal is not None:
                direction=1 if self.goal>self.start else -1
                self.entered_goal_band |= abs(self.mm-self.goal)<=1
                if self.status!="0x40":
                    self.stop("drive unexpectedly disabled")
                elif (direction*(self.mm-self.start)<-.5
                      or self.reverse_guard.trips(self.start,self.goal,previous_mm,self.mm,speed,
                                                  complete=self.bad_since is None)
                      or (recovery_ref is not None and direction*(self.mm-recovery_ref)<-.5)):
                    self.stop("reverse response")
                elif direction*(self.mm-self.goal)>.9:
                    self.stop("valid position beyond 0.9 mm overshoot guard")
                elif self.entered_goal_band and self.mm>self.goal+2:
                    self.stop("outward excursion beyond target envelope")
        if self.bad_since is not None:
            self.record("strict_hold_end",ms=(self.clock()-self.bad_since)*1000,
                        recovered=self.fault is None,mm=self.mm)
        self.bad_since=None
        self.jump_reference=None
        self.last_good=self.clock()
        self.last_speed=speed
        if self.ready and not self.fault:
            self.last_valid_status = s
        if self.enabled and not self.fault:
            self.retry.observed(self.mm,speed,self.last_good)
        return True

    def command(self,p):
        self.tick()
        if p==IDLE_LED:
            return
        if p==OFF:
            self.deferred_position=None
            self.write(p)
            self.enabled=False
            self.goal=None
            self.retry.packet=None
            return
        if self.fault:
            return
        if p==CURRENT and not self.enabled:
            self.write(p)
            return
        if not (p==ON or (len(p)==7 and p[0]==23 and p[-2:]==b"\r\n")):
            self.stop("unexpected driver opcode")
            return
        if (self.bad_since is not None or self.last_good is None or
                self.clock()-self.last_good>=.025 or not self.ready):
            if p[0]==23 and self.enabled and self.bad_since is not None:
                self.deferred_position=(self.clock(),p)
            self.record("strict_withheld",opcode=p[0])
            return
        if p==ON:
            if self.enabled or self.status!="0x00":
                self.stop("unexpected enable")
                return
            self.enabled=True
        else:
            self.deferred_position=None
            if not self.enabled or self.status!="0x40":
                self.stop("target without confirmed enable")
                return
            angle=struct.unpack("<f",p[1:5])[0]
            if not math.isfinite(angle) or not 0<=angle<=1.67 or not 34.97<=width(angle)<=78.03:
                self.stop("target outside bench range")
                return
            self.start=self.mm
            new_goal=width(angle)
            if new_goal!=self.goal:
                self.entered_goal_band=abs(self.mm-new_goal)<=1
            self.goal=new_goal
        self.write(p)
        self.record("strict_tx",opcode=p[0])
        if p[0]==23:
            self.retry.begin(p,self.start,self.goal,self.clock())

    def check_retry(self):
        self.tick()
        if (self.fault or not self.enabled or self.bad_since is not None or self.goal is None
                or not self.ready or self.status!="0x40" or self.last_good is None
                or self.clock()-self.last_good>=.012 or self.deferred_position is not None):
            return
        now=self.clock()
        action=self.retry.decision(now)
        if action=="stop":
            self.stop("no gripper response to three identical position writes")
        elif action=="repeat":
            # Reuse the original seven bytes. Do not reset motion guards or their origin.
            self.write(self.retry.packet)
            self.retry.written(self.clock())
            self.record("no_motion_retry",ordinal=self.retry.count,goal_mm=self.goal,
                        width_mm=self.mm,speed_rad_s=self.last_speed)


    def flush_position(self):
        self.tick()
        if self.deferred_position is None or self.bad_since is not None or self.fault:
            return
        stamp,p=self.deferred_position
        self.deferred_position=None
        if self.clock()-stamp>=.025:
            self.stop("deferred position expired")
        else:
            self.command(p)


def start(b):
    import pty
    import termios
    import tty
    if b.kind=="live":
        wire=os.open("/dev/ttyUSB60",os.O_RDWR|os.O_NOCTTY|os.O_NONBLOCK)
        cfg=termios.tcgetattr(wire)
        assert cfg[4]==termios.B460800 and not cfg[3]&(termios.ICANON|termios.ECHO)
    else:
        picture,wire=pty.openpty()
        tty.setraw(wire)
        threading.Thread(target=b.simulate,args=(picture,),daemon=True).start()
    master,slave=pty.openpty()
    tty.setraw(slave)
    def write(p):
        if os.write(wire,p)!=len(p):
            raise OSError("short motor USB write")
    gate=Boundary(write,b.log)
    def run():
        stream,requests=bytearray(),bytearray()
        try:
            while True:
                readable,_,_=select.select([wire,master],[],[],.002)
                gate.tick()
                if wire in readable:
                    stream.extend(os.read(wire,32768))
                    for obj in motor_events(stream):
                        if gate.accept(obj):
                            msg=(json.dumps(obj,separators=(",",":"))+"\r\n").encode()
                            os.write(master,msg)
                if master in readable:
                    requests.extend(os.read(master,4096))
                    while len(requests)>=7:
                        p=bytes(requests[:7])
                        del requests[:7]
                        gate.command(p)
                gate.flush_position()
                gate.check_retry()
        except BaseException as exc:
            gate.stop("USB boundary error: "+str(exc))
    threading.Thread(target=run,daemon=True).start()
    return os.ttyname(slave)
