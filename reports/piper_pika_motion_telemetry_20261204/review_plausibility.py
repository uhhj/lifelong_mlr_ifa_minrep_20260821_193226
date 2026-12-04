"""Offline replay of the actual USB segments plus mixed-fault and timeout probes."""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from unittest.mock import patch
from strict_transport import BadFrame, Boundary, OFF, motor_events, width


def inbound(path):
    with path.open("rb") as f:
        head = f.read(24)
        assert head[:4] == bytes.fromhex("d4c3b2a1") and struct.unpack_from("<I", head, 20)[0] == 220
        while header := f.read(16):
            sec, us, size, total = struct.unpack("<IIII", header)
            pkt = f.read(size)
            assert len(pkt) == total == size
            if pkt[8:11] == b"C\x03\x82" and pkt[64:]:
                yield sec * 10**9 + us * 1000, pkt


def replay(base, path):
    chunks = list(inbound(path))
    buf = bytearray()
    decoded = []
    for i, (t, packet) in enumerate(chunks):
        buf.extend(packet[64:])
        decoded.extend((i, t, obj) for obj in motor_events(buf))
    k, = [j for j, (_, _, obj) in enumerate(decoded) if isinstance(obj, dict)
          and obj["motor"]["Position"] < -1e150 and obj["motor"]["Current"] == 1068725436]
    before, bad, after = decoded[k-1:k+2]
    with tempfile.TemporaryDirectory() as work:
        p = Path(work)
        (p/"trial.json").write_text(json.dumps(dict(stage="recover", start_mm=35)))
        os.environ.update(PIKA_BENCH_SIM="1", PIKA_BENCH_ROOT=work)
        spec = importlib.util.spec_from_file_location("review_guard", base/"wire_guard.py")
        g = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(g)
        clock = [before[1]]
        g.guard.clock = lambda: clock[0]/1e9
        stops = []
        g.guard.write = lambda data: stops.append(data.hex())
        events = []
        g.guard.record = lambda name, **kw: events.append(dict(event=name, **kw))
        g.guard.enabled = g.guard.ready = True
        g.guard.start, g.guard.goal, g.guard.mm = 35., 66., width(before[2]["motor"]["Position"])
        g.guard.last_good = clock[0]/1e9
        # Start at a real report header boundary; include all USB fragments through recovery.
        first = 1 + decoded[k-2][0]
        holds = set()
        for t, pkt in chunks[first:after[0]+1]:
            clock[0] = t
            with patch("time.time_ns", return_value=t):
                g.packet(t, pkt)
            if g.guard.bad_since is not None:
                assert not (p/"enabled_ready").exists() and not (p/"guard_ready").exists()
                holds.add(t)
        assert holds and not stops and g.guard.fault is None
        rows = [json.loads(l) for l in (p/"accepted.jsonl").read_bytes().splitlines()]
        assert [r[0] for r in rows] == [before[1], after[1]], rows
        assert (p/"enabled_ready").exists()
        assert [e["event"] for e in events] == ["bad_motor_report","strict_hold","strict_hold_end"]
        assert events[0]["kind"] == "physically_impossible_fields"
        g.file_lock.close()
        g.accepted_file.close()
    return dict(capture_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                good_before_mm=round(rows[0][1],3), prior_speed=rows[0][3],
                corrupt_angle=bad[2]["motor"]["Position"], corrupt_current=bad[2]["motor"]["Current"],
                recovered_mm=round(rows[1][1],3), recovery_ms=(after[1]-bad[1])/1e6,
                position_permit_during_hold=False, disabled=False), before[2], bad[2]


def extra(sample, corrupt):
    def run(case, reports, expected, timeout=False):
        time = [0.]
        tx = []
        b = Boundary(tx.append, lambda *a, **kw: None, clock=lambda:time[0])
        b.start, b.goal, b.mm = 35., 66., width(sample["motor"]["Position"])
        b.enabled = True
        b.last_good = 0.
        b.accept(sample)
        for n, obj in enumerate(reports,1):
            time[0] = n*.005
            # Exercise the real logical parser too, including NaN and missing-field events.
            stream = bytearray(json.dumps(obj).encode()+b"\r\n")
            parsed, = motor_events(stream)
            b.accept(parsed)
            if b.bad_since is not None and not b.fault:
                b.command(struct.pack("<Bf2s",23,1.15,b"\r\n"))
                assert not tx
        if timeout:
            time[0] = .025
            b.tick()
        assert b.fault == expected, (case,b.fault,expected)
        assert tx == ([OFF] if expected else [])
        return dict(fault=b.fault, position_writes=sum(p[0]==23 for p in tx))
    def changed(**fields):
        o = deepcopy(sample)
        for key, value in fields.items():
            group, attr = key.split(".")
            o[group][attr] = value
        return o
    cases = {}
    shift = changed(**{"motorstatus.Voltage":2., "motorstatus.DriverTemp":1077424947,
            "motorstatus.MotorTemp":sample["motorstatus"]["DriverTemp"],
            "motorstatus.Status":hex(int(sample["motorstatus"]["MotorTemp"]))})
    for k, obj in (
        ("word_shift",shift),("nonfinite",changed(**{"motor.Speed":float("nan")})),
        ("current_only",changed(**{"motor.Current":10001})),
        ("angle_only",changed(**{"motor.Position":3.001}))):
        cases[k]=run(k,[obj,sample],None)
    cases["double_corrupt"]=run("double",[corrupt,corrupt],"consecutive invalid motor reports")
    cases["timeout"]=run("timeout",[corrupt],"25 ms without a fresh complete report",True)
    cases["undervoltage"]=run("low supply",[changed(**{"motorstatus.Voltage":2.})],"drive state, voltage or encoder range")
    cases["mixed_alarm"]=run("mixed alarm",[changed(**{"motor.Current":10001,"motorstatus.Status":"0x1D"})],"abnormal drive in incomplete report")
    cases["mixed_reverse"]=run("mixed reverse",[changed(**{"motor.Current":10001,"motor.Speed":-.4})],"reverse response")
    cases["mixed_overspeed"]=run("mixed overspeed",[changed(**{"motor.Position":3.001,"motor.Speed":2.5})],"speed exceeded 2 rad/s")
    return cases


if __name__ == "__main__":
    out, before, corrupt = replay(Path(sys.argv[1]),Path(sys.argv[2]))
    print(json.dumps(dict(archive=out,injected=extra(before,corrupt)),indent=2))
