"""Summarize live feedback from an idle Pika serial port without writing to it."""
import collections
import datetime
import json
import math
import os
import re
import select
import sys
import termios
import time


def sample(port):
    header = re.compile(rb'\{\s*"motor"\s*:\s*\{')
    fd = os.open(port, os.O_RDONLY | os.O_NONBLOCK | os.O_NOCTTY)
    states = collections.Counter()
    speeds, volts = [], []
    start = time.monotonic()
    first = last = None
    buf = bytearray()
    try:
        if termios.tcgetattr(fd)[4] != termios.B460800:
            raise RuntimeError('Unexpected serial baud rate')
        while time.monotonic() - start < 3.5:
            if not select.select([fd], [], [], .08)[0]:
                continue
            payload = os.read(fd, 65536)
            if not payload:
                break
            buf.extend(payload)
            marks = list(header.finditer(buf))
            for u, v in zip(marks, marks[1:]):
                try:
                    row = json.loads(buf[u.start():v.start()])
                    status = int(row['motorstatus']['Status'], 16)
                    speed = float(row['motor']['Speed'])
                    voltage = float(row['motorstatus']['Voltage'])
                except (TypeError, KeyError, ValueError):
                    continue
                if time.monotonic()-start < .35 or not all(map(math.isfinite, (speed, voltage))):
                    continue
                last = datetime.datetime.now().astimezone().isoformat(timespec='milliseconds')
                first = first or last
                states[hex(status)] += 1
                speeds.append(abs(speed))
                volts.append(voltage)
            if marks:
                del buf[:marks[-1].start()]
            if len(buf) > 8192:
                buf.clear()
    finally:
        os.close(fd)
    return dict(first=first, last=last, status_counts=states, max_abs_speed_rad_s=max(speeds,default=None),
                min_voltage_v=min(volts,default=None), max_voltage_v=max(volts,default=None))


if __name__=='__main__':
    print(json.dumps(sample(sys.argv[1])))
