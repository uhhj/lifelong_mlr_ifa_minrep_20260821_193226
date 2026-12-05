"""Validate the existing B1 entry and USB adapter on archived data and a pseudoterminal."""
from collections import Counter
import json
import os
import pty
import select
import struct
import sys
import termios
import threading
import time
import tty
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def load_wire(path):
    stream = path.read_bytes()
    assert stream[:4] == bytes.fromhex("d4c3b2a1")
    packets = Counter()
    i = 24
    while i + 16 <= len(stream):
        size = struct.unpack_from("<I", stream, i + 8)[0]
        record = stream[i + 16:i + 16 + size]
        assert len(record) == size
        if record[8:11] == b"S\x03\x02" and len(record) > 64:
            packets[record[64:]] += 1
        i += 16 + size
    return packets


def replay(runner, archived):
    entries = [json.loads(line) for line in archived.open(encoding="utf-8")]
    profile = runner.PROFILES[runner.NATIVE_SIX]
    assert profile["physical_binary17"] is True
    assert entries[0]["policy"]["sha256"] == profile["sha256"]
    rows = [r for r in entries if r.get("mode") == "execute" and r["event"] == "prediction"]
    origin = next(r["mono_ns"] for r in entries if r["event"] == "start")
    clock = [origin]
    logged, fake_usb, fake_arm = [], [], []

    class Feedback:
        active = False
        passive_fingers = True

        def ready(self, now):
            assert now >= origin

        def observation(self, now):
            return self.q

        def observation_sample(self, now):
            return self.q, {}

    def arm_send(target, receipts):
        fake_arm.append(target[:6])
        receipts.extend([0x155, 0x156, 0x157])

    def grip_send(width, *, deadline_ns):
        assert clock[0] < deadline_ns
        fake_usb.append((width, clock[0]))
        return clock[0]

    state = Feedback()
    arm = SimpleNamespace(command=arm_send)
    session = runner.Session(state, arm, logged.append, origin, profile=profile, b3_tracking=True)
    session.gripper = SimpleNamespace(verify_feedback=lambda *a, **k: None, command_once=grip_send)
    with patch.object(runner.time, "monotonic_ns", lambda: clock[0]):
        for active in (False, True):
            state.active = active
            session.started = origin if active else 0
            session.last_sent = origin
            session.last_sample = 0
            session.previous = rows[0]["measured_at_send"]
            if active:
                session.jaw_control.confirm_open_start(session.previous[6])
            for row in rows:
                message = {key: row[key] for key in ("stamp", "p", "q", "full", "images")}
                clock[0] = row["mono_ns"]
                state.q = row["measured_at_send"]
                session.beat = clock[0]
                session.requested = row["stamp"]
                session.prediction(message, clock[0])
            if not active:
                assert not fake_usb and not fake_arm
    assert len(fake_arm) == len(rows) == 417
    assert [width for width, _ in fake_usb] == [41., 66., 41., 66.]
    assert all(b[1] - a[1] >= 2_000_000_000 for a, b in zip(fake_usb, fake_usb[1:]))
    assert len([r for r in logged if r.get("pika_write_sent")]) == 4
    return dict(preview_hardware_calls=0, replayed_steps=len(fake_arm),
                binary_commands=[[width, (ts-origin)/1e9] for width, ts in fake_usb])


def pty_check(backend):
    master, slave = pty.openpty()
    tty.setraw(slave)
    settings = termios.tcgetattr(slave)
    settings[4:6] = [termios.B460800] * 2
    termios.tcsetattr(slave, termios.TCSANOW, settings)
    name = os.ttyname(slave)
    quit_fixture = threading.Event()
    captured = []
    reply = {"enabled": False, "goal": 66., "position": 66., "current": 0.}

    def angle(opening):
        lo, hi = 0., 1.67
        for _ in range(24):
            mid = (lo + hi) / 2
            if backend.position_mm(mid) < opening:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    def fixture():
        arrived = bytearray()
        while not quit_fixture.is_set():
            if select.select([master], [], [], .006)[0]:
                arrived.extend(os.read(master, 8192))
            while len(arrived) >= 7:
                packet = bytes(arrived[:7])
                del arrived[:7]
                captured.append(packet)
                if packet==backend.ON:
                    reply["enabled"] = True
                if packet==backend.OFF:
                    reply["enabled"] = False
                    reply["goal"] = reply["position"]
                for target, command in backend.POSITION.items():
                    if packet==command:
                        reply["goal"]=target
            gap=reply["goal"] - reply["position"]
            step=max(-.8, min(.8, gap)) if reply["enabled"] else 0
            reply["position"]+=step
            speed=0. if step==gap or not reply["enabled"] else (.5 if step>0 else -.5)
            record = dict(motor=dict(Position=angle(reply["position"]), Speed=speed,
                                     Current=reply["current"] if reply["enabled"] else 0),
                          motorstatus=dict(Status="0x40" if reply["enabled"] else "0x00",
                                           Voltage=24.2, BusCurrent=.2 if reply["enabled"] else 0,
                                           DriverTemp=35, MotorTemp=30))
            os.write(master, (json.dumps(record)+"\n").encode())

    thread=threading.Thread(target=fixture,daemon=True)
    thread.start()
    try:
        with patch.object(backend,"PORT",name):
            dev=backend.PikaBinaryUSB()
        try:
            time.sleep(.19)
            assert captured==[]
            dev.switch(True)
            time.sleep(.13)
            assert dev.command_once(41., deadline_ns=time.monotonic_ns()+100_000_000) is not None
            assert dev.command_once(66., deadline_ns=time.monotonic_ns()+100_000_000) is None
            time.sleep(2.1)
            assert dev.command_once(66., deadline_ns=time.monotonic_ns()+100_000_000) is not None
            reply["current"]=1000.
            until=time.monotonic()+.25
            while dev.boundary.fault is None and time.monotonic()<until:
                time.sleep(.003)
            assert dev.boundary.fault and "1 A" in dev.boundary.fault
            dev.request_off()
            dev.confirm_off()
            assert not dev.owned
        finally:
            dev.close()
    finally:
        quit_fixture.set()
        thread.join()
        os.close(master)
        os.close(slave)
    codes=[packet[0] for packet in captured]
    assert codes[:4]==[0x0F,0x0B,0x17,0x17] and set(codes[4:])=={0x0A}
    return dict(ptty_opcodes=[hex(c) for c in codes], overcurrent_stop=True,
                preview_writes=0, short_interval_blocked=True, disabled_confirmed=True)


if __name__ == "__main__":
    console, archive, wire, out = map(Path, sys.argv[1:])
    sys.path.insert(0,str(console.resolve()))
    import pika_binary_usb as backend
    import runner
    counts=load_wire(wire)
    expected={command:5 for command in backend.POSITION.values()} | {backend.CURRENT:1,backend.ON:1,backend.OFF:1}
    assert counts==expected
    result = dict(wire_matches={packet.hex():count for packet,count in counts.items()},
                  session=replay(runner,archive), transport=pty_check(backend))
    out.write_text(json.dumps(result,indent=2)+"\n")
