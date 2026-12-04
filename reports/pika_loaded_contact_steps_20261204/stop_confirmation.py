"""Bounded, OFF-only confirmation after the position-command producer exits."""
import json
import time

class ConfirmOff:
    def __init__(self, start):
        self.start = start
        self.last = self.still = None
        self.corrective = None
        self.count = 0

    def sample(self, t, status, speed, valid):
        if self.last is not None and (t < self.last or t-self.last >= .025):
            self.still = None
        self.last = t
        self.count += 1
        if not valid or status != "0x00" or speed != 0:
            self.still = None
            if valid and status == "0x40" and self.corrective is None:
                self.corrective = t
                return "off"
            return "wait"
        if self.still is None:
            self.still = t
        if t-self.start >= 1.0 and t-self.still >= .500:
            return "confirmed"
        return "wait"

def verify(path):
    import os
    import select
    from pathlib import Path
    from strict_transport import motor_events, impossible_fields, OFF
    device = Path("/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0")
    if device.resolve(strict=True) != Path("/dev/ttyUSB0"):
        raise RuntimeError("unexpected fixture endpoint")
    fd = os.open(device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    decision = ConfirmOff(time.monotonic())
    buf = bytearray()
    events = []
    prior = None
    confirmed = False
    try:
        # Flush stale queued input after the exclusive ROS reader has closed.
        import termios
        termios.tcflush(fd, termios.TCIFLUSH)
        while time.monotonic()-decision.start < 3.0 and not confirmed:
            if not select.select([fd], [], [], .012)[0]:
                continue
            buf.extend(os.read(fd, 8192))
            for obj in motor_events(buf):
                t=time.monotonic()
                valid=isinstance(obj, dict) and not impossible_fields(obj, prior)
                m=obj["motor"] if valid else {}
                s=obj["motorstatus"] if valid else {}
                valid=bool(valid and 0 <= m["Position"] <= 1.67 and 21 <= s["Voltage"] <= 27)
                if valid:
                    prior=s
                result=decision.sample(t,s.get("Status"),m.get("Speed"),valid)
                if result=="off":
                    if os.write(fd,OFF)!=len(OFF):
                        raise RuntimeError("incomplete shutdown write")
                    events.append(dict(event="corrective_off",wall_ns=time.time_ns()))
                elif result=="confirmed":
                    confirmed=True
                else:
                    confirmed=False
        return confirmed
    finally:
        os.close(fd)
        path.write_text(json.dumps(dict(confirmed=confirmed,frames=decision.count,
                                        events=events,end_ns=time.time_ns()))+"\n")

if __name__=="__main__":
    from pathlib import Path
    import sys
    sys.exit(0 if verify(Path(sys.argv[1])) else 72)
