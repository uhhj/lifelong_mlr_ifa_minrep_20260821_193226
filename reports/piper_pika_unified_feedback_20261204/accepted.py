"""The action loop reads only frames admitted by the independently running USB monitor."""
import json
from pathlib import Path
import time
from types import SimpleNamespace

class Reader:
    def __init__(self, root, record):
        self.root = root
        self.record = record
        self.file = None
        self.part = b""

    def sample(self, deadline, fresh=True):
        if self.file is None:
            self.file = (self.root/"accepted.jsonl").open("rb")
            self.file.seek(0, 2)
        while time.monotonic() < deadline:
            if fresh and (self.root/"guard_stop").exists():
                raise RuntimeError("independent feedback guard stopped")
            piece = self.file.readline()
            if not piece:
                time.sleep(.0005)
                continue
            self.part += piece
            if not self.part.endswith(b"\n"):
                continue
            ns, mm, rad, speed, volts, status, current = json.loads(self.part)
            self.part = b""
            if not 0 <= time.time_ns()-ns < 25_000_000:
                continue
            self.record("accepted_feedback", source_ns=ns, mm=mm, velocity=speed, status=status)
            m=SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(to_nsec=lambda:ns)),
                angle=rad, velocity=speed, voltage=volts, status=status, effort=current,
                enable=status=="0x40", error=status not in ("0x00","0x40"))
            return time.monotonic(),m,mm
        raise RuntimeError("validated feedback timeout")
