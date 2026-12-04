"""Physical USB feedback for an unpowered-drive dry run. The device fd is read-only."""
import json
import math
import os
import re
import select
import termios
import time
import threading
from collections import deque

HEADER=re.compile(rb'\{\s*"motor"\s*:\s*\{')

def width(rad):
    def side(r):
        a=math.radians(136.01)-r
        return math.sqrt(.058**2-(.0325*math.sin(a)-.01456)**2)+.0325*math.cos(a)
    return 2000*(side(rad)-side(0))

class PassiveFingers:
    def __init__(self):
        self.fd=os.open('/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0',os.O_RDONLY|os.O_NONBLOCK|os.O_NOCTTY)
        attrs=termios.tcgetattr(self.fd)
        if attrs[4]!=termios.B460800 or attrs[3] & (termios.ICANON|termios.ECHO):
            os.close(self.fd)
            raise ValueError("夹爪串口配置与台架不一致")
        self.queue=deque(maxlen=512)
        self.lock=threading.Lock()
        self.end=threading.Event()
        self.error=None
        self.reader=threading.Thread(target=self.read,daemon=True)
        self.reader.start()

    def read(self):
        buf=bytearray()
        try:
            while not self.end.is_set():
                if not select.select([self.fd],[],[],.025)[0]: continue
                data=os.read(self.fd,65536)
                if not data: raise OSError("夹爪反馈串口中断")
                now=time.monotonic_ns()
                buf.extend(data)
                matches=list(HEADER.finditer(buf))
                for a,b in zip(matches,matches[1:]):
                    try:
                        j=json.loads(bytes(buf[a.start():b.start()]))
                        m,s=j["motor"],j["motorstatus"]
                        rad=float(m["Position"]); current=float(m["Current"]); status=int(s["Status"],16)
                        valid=(0<=rad<=1.67 and 21<=float(s["Voltage"])<=27 and math.isfinite(current) and math.isfinite(float(m["Speed"])))
                        sample=(now,width(rad),status if valid else -1,current)
                    except (KeyError,ValueError,TypeError,OverflowError):
                        continue
                    with self.lock: self.queue.append(sample)
                if matches: del buf[:matches[-1].start()]
                if len(buf)>4096: buf.clear()
        except Exception as exc: self.error=exc

    def drain(self,state):
        if self.error is not None: raise RuntimeError(str(self.error))
        with self.lock:
            while self.queue:
                row=self.queue.popleft()
                if state.active and (row[2]!=0 or not 64<=row[1]<=68):
                    raise ValueError("预演中夹爪偏离 66 mm 或失能反馈异常")
                state.widths.append(row)

    def close(self):
        self.end.set()
        self.reader.join()
        os.close(self.fd)
