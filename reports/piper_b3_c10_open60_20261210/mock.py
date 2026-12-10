"""Replay only the archived jaw predictions through the deployed Session, in memory."""
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def run(station, logs):
    sys.path.insert(0, str(station))
    import runner
    from bus import DRIVES
    from pika_usb17 import POSITION

    class Arm:
        def drain(self, state):
            pass

        def start_joint_mode(self):
            pass

        def command(self, target, receipts):
            assert target[6] == 0
            receipts.extend((0x155, 0x156, 0x157))

    class Jaw:
        def __init__(self):
            self.intents = []
            self.enables = 0

        def drain(self, state):
            pass

        def enable(self):
            self.enables += 1

        def move(self, target):
            opcode, position, end = struct.unpack("<Bf2s", POSITION[target])
            assert opcode == 0x17 and end == b"\r\n" and math.isfinite(position)
            self.intents.append(target)
            return clock.now

    def simulate(key, values, seconds):
        profile = runner.PROFILES[key]
        assert runner.uses_i1_pika_usb17(profile)
        base = 10_000_000_000
        clock.now = base
        state = runner.I1PikaState(base-2_000_000_000)
        arm, jaw = Arm(), Jaw()
        events = []
        session = runner.Session(state, arm, events.append, base, profile=profile, b3_tracking=True)
        session.gripper = jaw
        fixed_joints = [math.radians(x) for x in (-18.68, 60.391, -41.037, 37.631, 70., -36.318)]
        def predict(now, aperture):
            clock.now = now
            state.status = (now, bytes((1,0,1,0,0,0,0,0)))
            state.drives.update({i: (now,0x40) for i in DRIVES})
            state.joints.append((now,now,fixed_joints))
            state.widths.append((now,60.0,0x40,None))
            session.beat = session.requested = now
            session.prediction(dict(stamp=now,q=fixed_joints+[60.],p=fixed_joints+[aperture],
                                    full=True,images={}),now)
        transitions = []
        with patch.object(runner, "time", clock):
            predict(base,70.)
            assert not jaw.intents and not jaw.enables and not any("sent" in e for e in events)
            session.begin(base)
            assert jaw.enables == 1
            for n,(aperture,offset) in enumerate(zip(values,seconds),1):
                predict(base+int(offset*1e9),aperture)
                event = events[-1]
                assert event["sent_ids"] == [0x155,0x156,0x157]
                closed,opened = (15,60) if key == "B3-Drawer-C10-20261210" else (30,70)
                target = closed if aperture < 50 else opened
                assert event["pika_target_mm"] == target
                if event["pika_write_sent"]:
                    transitions.append(dict(frame=n,seconds=round(offset,3),target_mm=target))
        assert jaw.intents == [t["target_mm"] for t in transitions]
        return transitions

    clock = SimpleNamespace(now=0)
    clock.monotonic_ns = lambda: clock.now
    results = {}
    boundaries={}
    for key,profile in runner.PROFILES.items():
        if not runner.uses_i1_pika_usb17(profile):continue
        if profile["task"]!="B3":continue
        test=simulate(key,[72.,50.,49.99,35.,15.,50.,70.],[.04,.08,.12,.16,.2,.24,.28])
        values=[e["target_mm"] for e in test]
        assert values == ([60,15,60] if key=="B3-Drawer-C10-20261210" else [70,30,70])
        boundaries[key]=values
    for stamp in ("151807","152032","152202","161851","162003","162238"):
        path, = logs.glob(f"20261210_{stamp}_*B3*.jsonl")
        ev=[json.loads(row) for row in path.read_bytes().splitlines()]
        key=ev[0]["task"]
        assert key=="B3-Drawer-C10-20261210"
        first=next(r["mono_ns"] for r in ev if r["event"]=="start")
        rows=[r for r in ev if r.get("sent") and r.get("mode")=="execute"]
        old=[(i+1,int(r["pika_target_mm"])) for i,r in enumerate(rows) if r["pika_write_sent"]]
        result=simulate(key,[r["p"][6] for r in rows],[(r["mono_ns"]-first)*1e-9 for r in rows])
        new=[(r["frame"],r["target_mm"]) for r in result]
        assert new==[(i,15 if mm in (15,30) else 60) for i,mm in old]
        results[stamp]=dict(frames=len(rows),writes=result)
    return dict(replays=results,boundaries=boundaries,preview_sends=0)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),ensure_ascii=False))
