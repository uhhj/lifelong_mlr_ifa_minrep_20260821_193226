"""Replay real USB incident rows through the archived dispatch and STOP code with fake devices."""

import ast
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

from build_candidate import assemble


BAD_NS = 10_000_000_000
PROFILE = "B1-ode50-wrist-20261127"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, selected, scope):
    tree = ast.parse(path.read_text(encoding="utf8"))
    nodes = [node for node in tree.body if getattr(node, "name", None) in selected
             or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in selected for t in node.targets))]
    assert len(nodes) == len(selected), (path.name, selected)
    exec(compile(ast.Module(nodes, type_ignores=[]), path.name, "exec"), scope)


class Clock:
    def __init__(self, now):
        self.ns = now
        self.waits = 0

    def monotonic(self):
        return self.ns / 1e9

    def monotonic_ns(self):
        return self.ns

    def sleep(self, seconds):
        self.waits += 1
        self.ns += round(seconds * 1e9)


class Device:
    def __init__(self, clock, timeline, events):
        self.clock, self.timeline, self.events = clock, timeline, events

    def recent_with_current(self):
        rows = [((ns / 1e9, width, volt, status), 0.) for ns, width, volt, status in self.timeline if ns <= self.clock.ns]
        return [r for r, _ in rows], [c for _, c in rows]

    def motor_window(self, start_ns):
        return []

    def set_gripper_distance(self, goal):
        self.events.append(("pika_target", self.clock.ns, goal))
        return True


class Arm:
    def __init__(self, clock, pose, events, fault_after_command):
        self.clock, self.pose, self.events = clock, pose, events
        self.fault_after_command = fault_after_command

    def drain(self, state):
        now = self.clock.ns
        stopped = any(r[0] == "stop" for r in self.events)
        state.status = (now, bytes((1, int(stopped), 1, 0, 0, 0, 0, 0)))
        state.joints.append((now, now, self.pose))
        state.drives.update({i: (now, 64) for i in range(0x261, 0x267)})

    def command(self, target, sent_ids):
        self.events.append(("arm_target", self.clock.ns, None))
        if self.fault_after_command:
            self.clock.ns = BAD_NS + 200_000

    def stop(self):
        self.events.append(("stop", self.clock.ns, None))


def stop_block(path):
    tree = ast.parse(path.read_text(encoding="utf8"))
    guard = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "guard")
    [body] = [node.finalbody for node in ast.walk(guard) if isinstance(node, ast.Try) and node.finalbody]
    return body


def time_rows(case):
    origin = case["frames"][1]["rx_ns"]
    return [(r["rx_ns"]-origin+BAD_NS,r["opening_mm"],r["voltage_v"],r["status"]) for r in case["frames"]]


def exercise(paths, timeline, bounds, profile, *, intent=False, prediction_age_ns=20_000_000,
             fault_after_command=False):
    from b1_placement import B1Placement, CLOSE_MM, RELEASE_MM
    from bus import State, TargetGuardFault, bounded_target
    from pika_limits import PIKA_MAX_WIDTH_MM, PIKA_TRACKING_LIMIT_MM

    clock = Clock(BAD_NS - 500_000)
    events, logs = [], []
    device = Device(clock, timeline, events)
    sdk = dict(math=math, time=clock, open_gripper=lambda: device,
               disable=lambda d: events.append(("usb_disable",clock.ns,None)))
    load(paths["manual_sdk.py"], {"FRAME_CONFIRM_S","ZERO_MIN_JUMP_MM","FRAME_RETURN_BAND_MM","fresh",
                                "validate_known","validate","checked_feedback"},sdk)
    grip_scope = dict(sdk, deque=deque, statistics=statistics, PIKA_MAX_WIDTH_MM=PIKA_MAX_WIDTH_MM,
                      PIKA_TRACKING_LIMIT_MM=PIKA_TRACKING_LIMIT_MM)
    load(paths["b1_gripper.py"], {"B1Gripper"}, grip_scope)
    gripper = grip_scope["B1Gripper"]()
    gripper.armed, gripper.bounds = True, bounds
    q = [0., .25, -.25, 0., .2, 0.]
    state = State(clock.ns)
    state.active = True
    state.last_other = clock.ns-2_000_000_000
    arm = Arm(clock,q,events,fault_after_command)
    arm.drain(state)
    gripper.drain(state)
    session_scope = dict(time=clock, math=math, NS=1_000_000_000, B1Placement=B1Placement, CLOSE_MM=CLOSE_MM,
                         RELEASE_MM=RELEASE_MM, FIXED_B1_PROFILES={PROFILE:profile["sha256"]},
                         bounded_target=bounded_target, TargetGuardFault=TargetGuardFault)
    load(paths["runner.py"], {"Session","SAFETY_NS","FRESH_NS"}, session_scope)
    session = session_scope["Session"](state,arm,logs.append,clock.ns,profile=profile)
    session.started = session.last_sent = BAD_NS-100_000_000
    session.gripper = gripper
    session.previous = q + [timeline[0][1]]
    clock.ns = BAD_NS-200_000 if fault_after_command else BAD_NS+200_000
    stamp = clock.ns-prediction_age_ns
    session.requested = stamp
    if intent:
        session.placement.aligned_ticks = 2
        session.placement.last_stamp = stamp - 33_000_000
    msg = dict(stamp=stamp,q=session.previous,p=session.previous,full=True,gate_execution=session.started,
               tip_xyz_mm=[0.,0.,0.],close_intent=intent,grasp_alignment=dict(stamp=stamp,aligned=intent),images={})

    error = None
    try:
        session.prediction(msg,clock.ns)
    except (ValueError, RuntimeError) as fault:
        error = str(fault)
        stop_scope = dict(session_scope, state=state, result=error, arm=arm, gripper=gripper, session=session,
                          log=logs.append, send=lambda ui, row: None, ui=None, outcome="aborted")
        body = stop_block(paths["runner.py"])
        exec(compile(ast.Module(body,type_ignores=[]),"frozen_stop_finally","exec"),stop_scope)
        assert "Pika 已反馈失能" in stop_scope["result"] and "已收到从臂 STOP 反馈" in stop_scope["result"]
    return dict(error=error, waits=clock.waits,
                new_targets=[dict(channel=k, after_bad_ms=round((t-BAD_NS)/1e6,6), goal=v)
                             for k,t,v in events if k.endswith("target")],
                stop_at_ms=next((round((t-BAD_NS)/1e6,6) for k,t,_ in events if k=="stop"),None),
                stop_calls=sum(k=="stop" for k,_,_ in events),usb_disable_calls=sum(k=="usb_disable" for k,_,_ in events),
                reviewed=[dict(kind=r["kind"],before_mm=r["before_mm"],after_mm=r["after_mm"]) for r in gripper.recoveries])


def recheck(root, dest):
    candidates = assemble(root,dest)
    cases = read(root/"b1_pika_negative_cases_private.json")
    depot = root/"gate1127/original"
    original = {name:depot/name for name in ("manual_sdk.py","b1_gripper.py")}
    original["runner.py"] = root/"b1_height_preview_1201/payload/runner.py"
    patched = {name:dest/name for name in original}
    for p in (depot/"bus.py",root/"gate1127/candidate/b1_placement.py"):
        assert sha(p)==cases["installed_hashes"][p.name]
    assert [ast.dump(r) for r in stop_block(original["runner.py"])] == [ast.dump(r) for r in stop_block(patched["runner.py"])]
    profile = read(root/"gate1127/round_1128/station/profiles.json")[PROFILE]
    sys.path[:0] = [str(root/"gate1127/candidate"),str(depot)]

    negative, zeros = (time_rows(cases[k]) for k in ("negative","zeros"))
    bounds = tuple(cases["negative"]["bounds_mm"])
    zero_bounds = tuple(cases["zeros"]["bounds_mm"])
    good, bad, back = negative
    tests = dict(
        archived_negative_original=exercise(original,negative,bounds,profile),
        archived_negative_candidate=exercise(patched,negative,bounds,profile),
        archived_double_zero_original=exercise(original,zeros,zero_bounds,profile),
        archived_double_zero_candidate=exercise(patched,zeros,zero_bounds,profile),
        recovered_with_both_targets=exercise(patched,negative,bounds,profile,intent=True),
        no_followup=exercise(patched,[good,bad],bounds,profile),
        late_return=exercise(patched,[good,bad,(BAD_NS+30_000_000,*back[1:])],bounds,profile),
        near_deadline_return=exercise(patched,[good,bad,(BAD_NS+24_000_000,*back[1:])],bounds,profile),
        lost_drive_on_bad=exercise(patched,[good,(*bad[:3],0),back],bounds,profile),
        lost_drive_on_return=exercise(patched,[good,bad,(*back[:3],0)],bounds,profile),
        low_voltage=exercise(patched,[good,(bad[0],bad[1],18.,bad[3]),back],bounds,profile),
        negative_then_zero=exercise(patched,[good,bad,(back[0],0.,*back[2:])],bounds,profile),
        two_negatives=exercise(patched,[good,bad,(back[0],bad[1],*back[2:])],bounds,profile),
        same_read_return=exercise(patched,[good,bad,(bad[0],*back[1:])],bounds,profile),
        positive_out_of_range=exercise(patched,[good,(bad[0],62.,*bad[2:]),back],bounds,profile),
        stale_after_recheck=exercise(patched,negative,bounds,profile,prediction_age_ns=98_000_000),
        isolated_zero_existing=exercise(patched,[zeros[0],zeros[1],zeros[-1]],zero_bounds,profile),
    )
    passes = {"archived_negative_candidate","recovered_with_both_targets","near_deadline_return","isolated_zero_existing"}
    for name, row in tests.items():
        if name in passes:
            assert row["stop_calls"]==row["usb_disable_calls"]==0 and row["waits"] and row["reviewed"] and row["new_targets"],(name,row)
        else:
            assert row["stop_calls"]==row["usb_disable_calls"]==1 and not row["new_targets"],(name,row)
    threshold = (back[0]-BAD_NS)/1e6
    assert all(r["after_bad_ms"]>=threshold for r in tests["recovered_with_both_targets"]["new_targets"])
    assert [r["channel"] for r in tests["recovered_with_both_targets"]["new_targets"]]==["arm_target","pika_target"]
    assert tests["archived_negative_original"]["error"] in cases["negative"]["end"]
    assert tests["archived_double_zero_candidate"]["error"] in cases["zeros"]["end"]
    assert tests["archived_double_zero_candidate"]["stop_at_ms"]<(zeros[-1][0]-BAD_NS)/1e6
    assert "25 ms" in tests["no_followup"]["error"] and "25 ms" in tests["late_return"]["error"]
    assert "已过期" in tests["stale_after_recheck"]["error"]
    assert "状态异常" in tests["lost_drive_on_bad"]["error"] and "状态异常" in tests["lost_drive_on_return"]["error"]
    mid_dispatch = exercise(patched,negative,bounds,profile,intent=True,fault_after_command=True)
    assert not mid_dispatch["error"] and not mid_dispatch["stop_calls"]
    assert [r["channel"] for r in mid_dispatch["new_targets"]] == ["arm_target","pika_target"]
    assert mid_dispatch["new_targets"][0]["after_bad_ms"] < 0
    assert mid_dispatch["new_targets"][1]["after_bad_ms"] >= threshold
    expired_dispatch = exercise(patched,negative,bounds,profile,intent=True,fault_after_command=True,
                                prediction_age_ns=98_000_000)
    assert "夹爪目标已过期" in expired_dispatch["error"]
    assert expired_dispatch["new_targets"] == [mid_dispatch["new_targets"][0]]
    assert expired_dispatch["stop_calls"] == expired_dispatch["usb_disable_calls"] == 1
    tests.update(fault_between_arm_and_pika=mid_dispatch,stale_pika_after_recheck=expired_dispatch)
    archives = {}
    for kind, timeline in (("negative", negative), ("zeros", zeros)):
        archives[kind] = dict(
            openings_mm=[round(row[1], 6) for row in timeline],
            archived_stop_ms=(cases[kind]["stop_ns"]-cases[kind]["frames"][1]["rx_ns"])/1e6,
            normal_return_ms=(timeline[-1][0]-BAD_NS)/1e6,
        )
    return dict(candidates_sha256=candidates, original_sha256=cases["installed_hashes"], stop_source_identical=True,
                incident_hashes={k:cases[k]["log_sha256"] for k in ("negative","zeros")},
                archived_feedback=archives, negative_wire_return_ms=threshold,
                double_zero_gap_ms=(zeros[2][0]-zeros[1][0])/1e6,
                tests=tests)


if __name__ == "__main__":
    print(json.dumps(recheck(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))
