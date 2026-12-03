"""Private bench USB boundary. Forward the stock driver's position bytes unchanged."""
import json
import math
import os
import re
import select
import struct
import threading
import time

START = re.compile(rb'\{\s*"motor"\s*:\s*\{')
OFF = bytes.fromhex("0a000000000d0a")
ON = bytes.fromhex("0b000000000d0a")
CURRENT = bytes.fromhex("0f0000803f0d0a")
IDLE_LED = bytes.fromhex("32000000000d0a")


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
                yield None
            return
        if first.start():
            if bytes(buf[:first.start()]).strip():
                yield None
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
            yield None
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
        except (KeyError,ValueError,TypeError):
            yield None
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

    def stop(self,reason):
        if self.fault is None:
            self.fault=reason
            self.write(OFF)
            self.record("strict_stop",reason=reason)
        self.enabled=False

    def tick(self):
        if self.enabled and (self.last_good is None or self.clock()-self.last_good>=.025):
            self.stop("25 ms without a fresh complete report")

    def accept(self,obj):
        self.tick()
        if obj is None:
            if self.bad_since is not None and self.enabled:
                self.stop("consecutive invalid motor reports")
            if self.bad_since is None:
                self.bad_since=self.clock()
                self.record("strict_hold")
            return False
        m,s=obj["motor"],obj["motorstatus"]
        rad,speed=m["Position"],m["Speed"]
        self.mm=width(rad)
        self.status=s["Status"]
        self.ready=(0<=rad<=1.67 and self.status in ("0x00","0x40") and 21<=s["Voltage"]<=27)
        if self.enabled:
            if not self.ready:
                self.stop("drive state, voltage or encoder range")
            elif abs(speed)>2.0:
                self.stop("speed exceeded 2 rad/s")
            elif self.goal is not None:
                direction=1 if self.goal>self.start else -1
                if self.status!="0x40":
                    self.stop("drive unexpectedly disabled")
                elif direction*(self.mm-self.start)<-.5 or direction*speed<-.20:
                    self.stop("reverse response")
                elif direction*(self.mm-self.goal)>.9:
                    self.stop("valid position beyond 0.9 mm overshoot guard")
        if self.bad_since is not None:
            self.record("strict_hold_end",ms=(self.clock()-self.bad_since)*1000,
                        recovered=self.fault is None,mm=self.mm)
        self.bad_since=None
        self.last_good=self.clock()
        return True

    def command(self,p):
        self.tick()
        if p==IDLE_LED:
            return
        if p==OFF:
            self.write(p)
            self.enabled=False
            self.goal=None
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
            self.record("strict_withheld",opcode=p[0])
            return
        if p==ON:
            if self.enabled or self.status!="0x00":
                self.stop("unexpected enable")
                return
            self.enabled=True
        else:
            if not self.enabled or self.status!="0x40":
                self.stop("target without confirmed enable")
                return
            angle=struct.unpack("<f",p[1:5])[0]
            if not math.isfinite(angle) or not 0<=angle<=1.67 or not 34.97<=width(angle)<=78.03:
                self.stop("target outside bench range")
                return
            self.start=self.mm
            self.goal=width(angle)
        self.write(p)
        self.record("strict_tx",opcode=p[0])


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
        except BaseException as exc:
            gate.stop("USB boundary error: "+str(exc))
    threading.Thread(target=run,daemon=True).start()
    return os.ttyname(slave)
