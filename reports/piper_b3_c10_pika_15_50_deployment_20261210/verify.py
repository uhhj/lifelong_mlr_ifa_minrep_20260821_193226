"""Replay archived C10 predictions against recorded pre-dispatch feedback; all devices are in memory."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

station, logs = map(Path, sys.argv[1:])
sys.path.insert(0, str(station))
import runner
from bus import DRIVES
from pika_usb17 import POSITION

key = 'B3-Drawer-C10-20261210'
cfg = runner.PROFILES[key]
assert runner.uses_i1_pika_usb17(cfg) and cfg['gripper_close_below_feedback']
assert hashlib.sha256((station.parent / cfg['checkpoint']).read_bytes()).hexdigest() == cfg['sha256']
cases = [(49, 51, 15), (49, 48, 50), (49, 49, 50), (50, 60, 50),
         (51, 60, 50), (49.999, 50, 15), (48.88047, 48.9, 15)]
for pred, width, goal in cases:
    assert runner.pika_binary_goal(cfg, pred, width) == goal
for k, profile in runner.PROFILES.items():
    if k != key and runner.uses_i1_pika_usb17(profile):
        for pred, width, _ in cases:
            assert runner.pika_binary_goal(profile, pred, width) == (runner.pika_close_mm(profile) if pred < 50 else runner.pika_open_mm(profile))

class Arm:
    def start_joint_mode(self):
        pass

    def command(self, target, receipts):
        assert target[6] == 0
        receipts.extend((0x155, 0x156, 0x157))

class Jaw:
    def __init__(self):
        self.moves = []
        self.enables = 0

    def enable(self):
        self.enables += 1

    def move(self, goal):
        assert POSITION[goal][0] == 0x17
        self.moves.append(goal)
        return clock.now

def feed(state, now, q):
    state.status = (now, bytes((1, 0, 1, 0, 0, 0, 0, 0)))
    state.drives.update({i: (now, 0x40) for i in DRIVES})
    state.joints.append((now, now, q[:6]))
    state.widths.append((now, q[6], 0x40, None))

summary = {}
for stamp in ('185124', '185250', '185443'):
    path, = logs.glob(f'20261210_{stamp}_*{key}.jsonl')
    ev = [json.loads(line) for line in path.read_bytes().splitlines()]
    start = next(r for r in ev if r['event'] == 'start')
    rows = [r for r in ev if r.get('mode') == 'execute' and r.get('sent')]
    assert ev[0]['policy']['sha256'] == cfg['sha256']
    clock = SimpleNamespace(now=start['mono_ns'])
    clock.monotonic_ns = lambda: clock.now
    differing = 0
    for active in (False, True):
        state = runner.I1PikaState(start['mono_ns'] - 2_000_000_000)
        jaw = Jaw()
        session = runner.Session(state, Arm(), lambda row: None, start['mono_ns'], profile=cfg, b3_tracking=True)
        session.gripper = jaw
        with patch.object(runner, 'time', clock):
            t = start['mono_ns']
            clock.now = session.beat = session.requested = t
            q = start['initial']
            feed(state, t, q)
            session.prediction(dict(stamp=t, q=q, p=q, full=True, images={}), t)
            if active:
                session.begin(t)
            goals = []
            for e in rows:
                t = e['mono_ns']
                clock.now = session.beat = t
                session.requested = e['stamp']
                measured = e['measured_at_send']
                feed(state, t, measured)
                result = session.prediction({s: e[s] for s in ('stamp', 'p', 'q', 'images', 'full')}, t)
                p, w = e['p'][6], measured[6]
                goal = 15 if p < 50 and p < w else 50
                assert result['pika_target_mm'] == goal and result['pika_decision_feedback_mm'] == w
                if active:
                    assert result['sent'][6] == goal and result['measured_at_send'][6] == w
                    assert result['sent_ids'] == [0x155, 0x156, 0x157]
                    assert result['pika_17_dispatch']['intent_mm'] == goal
                    assert result['sent'][:6] == e['sent'][:6]
                    differing += (goal == 15) != (p < 50 and p < e['q'][6])
                else:
                    assert 'sent' not in result and result['mode'] == 'preview'
                goals.append(goal)
        if active:
            changes = [g for i, g in enumerate(goals) if i == 0 or g != goals[i - 1]]
            assert jaw.enables == 1 and jaw.moves == changes
        else:
            assert not jaw.moves and jaw.enables == 0
    summary[stamp] = dict(frames=len(rows), close_targets=goals.count(15), open_targets=goals.count(50),
                          transitions=len(changes), decisions_different_from_camera_feedback=differing)
print(json.dumps(dict(runs=summary, boundary_cases=len(cases), model_sha256=cfg['sha256'])))
