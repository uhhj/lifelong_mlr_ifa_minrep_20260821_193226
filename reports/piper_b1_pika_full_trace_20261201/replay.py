"""Replay archived USB frames through the real parser, target writes and STOP logic."""

import ast
import base64
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import tempfile
import threading
from types import SimpleNamespace

from b1_pika_trace import ArmTargetReceipt, PikaTrace
from build_candidate import build


BAD_NS = 10_000_000_000
PROFILE = "B1-ode50-wrist-20261127"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path, names, scope):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    selected = [node for node in tree.body if getattr(node, "name", None) in names
                or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets))]
    assert len(selected) == len(names), path.name
    exec(compile(ast.Module(selected, type_ignores=[]), path.name, "exec"), scope)


def stop_body(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    guard = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "guard")
    [body] = [node.finalbody for node in ast.walk(guard) if isinstance(node, ast.Try) and node.finalbody]
    return body


class Clock:
    def __init__(self, timeline):
        self.ns = timeline[0][0] - 100_000
        self.timeline = deque(timeline)
        self.delivered = []
        self.emit = None

    def monotonic(self):
        return self.ns / 1e9

    def monotonic_ns(self):
        return self.ns

    def move(self, now):
        assert now >= self.ns
        while self.timeline and self.timeline[0][0] <= now:
            self.ns, data = self.timeline.popleft()
            self.emit(data)
            self.delivered.append((self.ns, data))
        self.ns = now

    def sleep(self, seconds):
        self.move(self.ns + round(seconds * 1e9))


def frames_for(case, mode):
    frames = case["frames"]
    origin = next(r["rx_ns"] for r in frames if r["width_mm"] <= 0)
    chosen = [r for r in frames if mode != "timeout" or r["rx_ns"] <= origin]
    readings, distances = [], {0.: 0.}
    for frame in chosen:
        raw = frame["usb_frame"].encode("ascii")
        motor = json.loads(raw)
        distances[float(motor["motor"]["Position"])] = frame["width_mm"] / 2
        if mode == "drive_fault" and frame["rx_ns"] > origin:
            motor["motorstatus"]["Status"] = "0x00"
            raw = json.dumps(motor, separators=(",", ":")).encode("ascii")
        readings.append((BAD_NS + frame["rx_ns"] - origin, raw))
    return readings, distances


def drive(paths, depot, case, bounds, profile, *, trace_enabled, close=False, mode="normal"):
    from b1_placement import B1Placement, CLOSE_MM, RELEASE_MM
    from bus import State, TargetGuardFault, bounded_target
    from pika_limits import PIKA_MAX_WIDTH_MM, PIKA_TRACKING_LIMIT_MM, sdk_target_width

    timeline, distances = frames_for(case, mode)
    clock = Clock(timeline)
    calls, control_log = [], []
    q = [0., .25, -.25, 0., .2, 0.]

    class NativeGripper:
        def __init__(self, port):
            self.serial_comm = SimpleNamespace(read_data=lambda: self.incoming)

        def get_distance(self, angle):
            return distances[angle]

        def set_gripper_distance(self, width):
            calls.append(("pika_target", clock.ns, width))
            return True

    sdk = dict(Gripper=NativeGripper, math=math, time=clock, threading=threading,
               deque=deque, json=json, re=re, PikaTrace=PikaTrace, sdk_target_width=sdk_target_width,
               disable=lambda d: calls.append(("pika_disable", clock.ns, None)))
    load(depot / "pika_usb.py", {"MOTOR"}, sdk)
    load(paths / "manual_sdk.py", {"ObservedGripper", "FRAME_CONFIRM_S", "ZERO_MIN_JUMP_MM",
                                  "FRAME_RETURN_BAND_MM", "fresh", "validate_known", "validate", "checked_feedback"}, sdk)
    device = sdk["ObservedGripper"]("offline")

    def emit(data):
        device.incoming = data
        device.serial_comm.read_data()

    clock.emit = emit
    grip_scope = dict(sdk, open_gripper=lambda: device, statistics=statistics, PIKA_MAX_WIDTH_MM=PIKA_MAX_WIDTH_MM,
                      PIKA_TRACKING_LIMIT_MM=PIKA_TRACKING_LIMIT_MM, validate=sdk["validate"])
    load(paths / "b1_gripper.py", {"B1Gripper"}, grip_scope)
    grip = grip_scope["B1Gripper"]()
    if trace_enabled:
        grip.trace = device.begin_trace()
    grip.armed, grip.bounds = True, bounds

    arm_scope = dict(PIKA_MAX_WIDTH_MM=PIKA_MAX_WIDTH_MM, math=math)
    load(depot / "agilex_arm.py", {"AgileXArm"}, arm_scope)
    arm_type = arm_scope["AgileXArm"]
    arm = arm_type.__new__(arm_type)
    arm.submitted = None
    arm.transport = SimpleNamespace(CAN_STATUS=SimpleNamespace(SEND_MESSAGE_SUCCESS=0))
    stopped = False

    def checked_wire(can_id, payload):
        if mode == "partial_can" and can_id == 0x156:
            return 1
        calls.append(("arm_frame", clock.ns, (can_id, list(payload))))
        return 0

    def joint_write(*joints):
        for can_id in (0x155, 0x156, 0x157):
            arm._checked_send(can_id, joints)
        if mode in ("between_writes", "stale_pika"):
            clock.move(BAD_NS + 200_000)

    def stop():
        nonlocal stopped
        stopped = True
        calls.append(("stop", clock.ns, None))

    def drain(state):
        state.status = (clock.ns, bytes((1, int(stopped), 1, 0, 0, 0, 0, 0)))
        state.joints.append((clock.ns, clock.ns, q))
        state.drives.update({i: (clock.ns, 64) for i in range(0x261, 0x267)})

    arm.original_send, arm.stop, arm.drain = checked_wire, stop, drain
    arm.interface = SimpleNamespace(JointCtrl=joint_write)
    state = State(clock.ns)
    state.active, state.last_other = True, clock.ns - 2_000_000_000
    clock.move(BAD_NS - 500_000)
    arm.drain(state)
    grip.drain(state)
    scope = dict(time=clock, math=math, NS=1_000_000_000, B1Placement=B1Placement, CLOSE_MM=CLOSE_MM,
                 RELEASE_MM=RELEASE_MM, FIXED_B1_PROFILES={PROFILE: profile["sha256"]},
                 bounded_target=bounded_target, TargetGuardFault=TargetGuardFault, ArmTargetReceipt=ArmTargetReceipt)
    load(paths / "runner.py", {"Session", "SAFETY_NS", "FRESH_NS"}, scope)
    assert scope["FRESH_NS"] == 100_000_000 and scope["SAFETY_NS"] == 500_000_000
    session = scope["Session"](state, arm, control_log.append, clock.ns, profile=profile)
    session.started = session.last_sent = BAD_NS - 100_000_000
    session.gripper, session.previous = grip, q + [case["frames"][0]["width_mm"]]
    clock.move(BAD_NS - 200_000 if mode in ("between_writes", "stale_pika") else BAD_NS + 200_000)
    stamp = clock.ns - (98_000_000 if mode in ("stale", "stale_pika") else 20_000_000)
    session.requested = stamp
    if close:
        session.placement.aligned_ticks = 2
        session.placement.last_stamp = stamp - 33_000_000
    msg = dict(stamp=stamp, q=session.previous, p=session.previous, full=True, gate_execution=session.started,
               tip_xyz_mm=[0., 0., 0.], close_intent=close, grasp_alignment=dict(stamp=stamp, aligned=close), images={})

    try:
        session.prediction(msg, clock.ns)
    except (ValueError, RuntimeError, OSError) as error:
        decision = str(error)
    else:
        decision = None
        clock.move(max(clock.ns, timeline[-1][0]))

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "offline.jsonl"
        scope.update(state=state, result=decision or "模拟回放正常结束", arm=arm, gripper=grip, session=session,
                     log=control_log.append, send=lambda ui, row: None, ui=None, outcome="aborted", path=path)
        exec(compile(ast.Module(stop_body(paths / "runner.py"), type_ignores=[]), "guard_finally", "exec"), scope)
        assert "Pika 已反馈失能" in scope["result"] and "已收到从臂 STOP 反馈" in scope["result"]
        rows = []
        if trace_enabled:
            [reference] = [row for row in control_log if row["event"] == "pika_full_trace"]
            assert reference["file"] == "offline/pika.jsonl"
            rows = [json.loads(line) for line in (path.parent / reference["file"]).read_bytes().splitlines()]
            assert all(a["mono_ns"] <= b["mono_ns"] for a, b in zip(rows, rows[1:]))
            raw = [(r["mono_ns"], base64.b64decode(r["raw_b64"])) for r in rows if r["event"] == "pika_usb_read"]
            assert raw == clock.delivered
            assert rows[-1]["event"] == "pika_trace_end" and rows[-1]["complete"]
            for row in rows:
                if row["event"] == "pika_usb_read":
                    [motor] = row["frames"]
                    assert base64.b64decode(motor["raw_b64"]) == base64.b64decode(row["raw_b64"])
            assert [(r["mono_ns"], (r["can_id"], r["joints_mdeg"])) for r in rows if r["event"] == "arm_target_sent"] == [
                (t, payload) for kind, t, payload in calls if kind == "arm_frame"]
            assert [(r["mono_ns"], r["goal_mm"]) for r in rows if r["event"] == "pika_target_write_end" and r["outcome"] == "sent"] == [
                (t, width) for kind, t, width in calls if kind == "pika_target"]
    return decision, calls, rows


def check_archive_capacity(case, destination, depot):
    timeline, distances = frames_for(case, "normal")
    packet = timeline[0][1]
    chunks = [packet] * 1600 + [b"unparsed\x00", packet[:31], packet[31:]]
    motor = json.loads(packet)
    motor["motorstatus"]["Status"] = "0x00"
    disabled = json.dumps(motor, separators=(",", ":")).encode("ascii")
    preview = [(100_000_000 + index * 6_000_000, disabled) for index in range(50)]
    latest_preview_ns = preview[-1][0]
    readings = [(latest_preview_ns + 2_000_000 + seq * 6_000_000, data) for seq, data in enumerate(chunks)]

    class NativeGripper:
        def __init__(self, port):
            self.serial_comm = SimpleNamespace(read_data=lambda: self.incoming)

        def get_distance(self, angle):
            return distances[angle]

        def enable(self):
            assert self.trace is not None and self.trace.start_ns == latest_preview_ns
            return True

    results = {}
    for capped in (False, True):
        clock = Clock(preview + readings)
        sdk = dict(Gripper=NativeGripper, math=math, time=clock, threading=threading, deque=deque,
                   json=json, PikaTrace=PikaTrace, re=re, statistics=statistics,
                   PIKA_MAX_WIDTH_MM=90)
        load(depot / "pika_usb.py", {"MOTOR"}, sdk)
        load(destination / "manual_sdk.py", {"ObservedGripper", "FRAME_CONFIRM_S", "ZERO_MIN_JUMP_MM",
                                             "FRAME_RETURN_BAND_MM", "fresh", "validate_known", "validate", "checked_feedback"}, sdk)
        device = sdk["ObservedGripper"]("offline")
        sdk["open_gripper"] = lambda: device
        load(destination / "b1_gripper.py", {"B1Gripper"}, sdk)
        grip = sdk["B1Gripper"]()

        def emit(data):
            device.incoming = data
            device.serial_comm.read_data()

        clock.emit = emit
        clock.move(latest_preview_ns)
        assert device.trace is None and grip.trace is None
        grip.switch(True)
        trace = grip.trace
        if capped:
            trace.MAX_READS = 1600
        clock.move(readings[-1][0])
        assert len(device.rows) == 1500
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            grip.save_trace(path, None, "模拟归档关闭", False)
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        raw = [row for row in rows if row["event"] == "pika_usb_read"]
        expected = chunks[:1600] if capped else chunks
        assert [base64.b64decode(row["raw_b64"]) for row in raw] == expected
        if not capped:
            assert not raw[-3]["frames"] and not raw[-2]["frames"]
            assert base64.b64decode(raw[-1]["frames"][0]["raw_b64"]) == packet
        footer = rows[-1]
        assert footer["complete"] == (not capped)
        assert footer["dropped_reads"] == len(chunks) - len(expected)
        assert footer["dropped_bytes"] == sum(map(len, chunks[len(expected):]))
        results["forced_limit" if capped else "long_record"] = dict(
            recorded_reads=footer["recorded_reads"], ring_frames=len(device.rows),
            dropped_reads=footer["dropped_reads"], complete=footer["complete"], capture_active_at_enable=True)
    return results


def case_evidence(rows):
    [start] = [row for row in rows if row["event"] == "pika_review_start"]
    [end] = [row for row in rows if row["event"] == "pika_review_end"]
    [stop] = [row for row in rows if row["event"] == "stop_requested"]
    assert start["kind"] in ("negative", "zero") and start["review_id"] == end["review_id"]
    targets = [row for row in rows if row["event"] in ("arm_target_sent", "pika_target_write_start", "pika_target_write_end")]
    assert all(not start["mono_ns"] <= row["mono_ns"] < end["mono_ns"] for row in targets)
    assert all(not BAD_NS <= row["mono_ns"] < end["mono_ns"] for row in targets)
    assert stop["arm_ack"] and stop["pika_disabled"]
    return dict(kind=start["kind"], abnormal_mm=start["abnormal"]["width_mm"],
                review_start_ms=(start["mono_ns"] - BAD_NS) / 1e6, deadline_ms=(start["deadline_ns"] - BAD_NS) / 1e6,
                review_end_ms=(end["mono_ns"] - BAD_NS) / 1e6, outcome=end["outcome"],
                followup_mm=end["followup"]["width_mm"] if end["followup"] else None,
                stop_ms=(stop["mono_ns"] - BAD_NS) / 1e6, raw_reads=rows[-1]["recorded_reads"],
                arm_frame_send_ms=[(r["mono_ns"] - BAD_NS) / 1e6 for r in targets if r["event"] == "arm_target_sent"],
                pika_target_send_ms=[(r["mono_ns"] - BAD_NS) / 1e6 for r in targets if r["event"] == "pika_target_write_end"])


def replay(work, destination, *, verify_installed=False):
    case_archive = read(work / "b1_pika_raw_trace_cases_private.json")
    metadata = read(work / "b1_pika_negative_cases_private.json")
    deployed = read(Path(__file__).parents[1] / "piper_b1_pika_negative_deploy_20261201/evidence.json")
    station = work / "b1_pika_negative_installed_1201"
    if verify_installed:
        expected = read(Path(__file__).with_name("evidence.json"))["candidate_sha256"]
        candidate_hashes = {name: sha(destination / name) for name in expected}
        assert candidate_hashes == expected
    else:
        candidate_hashes = build(station, destination, deployed["changes"])
    depot = work / "gate1127/original"
    placement = work / "gate1127/candidate"
    sys.path[:0] = [str(placement), str(depot)]
    for path in (depot / "agilex_arm.py", depot / "bus.py", placement / "b1_placement.py"):
        assert sha(path) == deployed["unchanged"][path.name]
    for key, case in case_archive.items():
        assert case["log_sha256"] == metadata[key]["log_sha256"]
    assert [ast.dump(node) for node in stop_body(station / "runner.py")[:2]] == [
        ast.dump(node) for node in stop_body(destination / "runner.py")[:2]]
    profile = read(work / "gate1127/round_1128/station/profiles.json")[PROFILE]
    cases = [
        ("archived_negative", "negative", False, "normal"),
        ("archived_double_zero", "zeros", False, "normal"),
        ("negative_with_close_intent", "negative", True, "normal"),
        ("review_timeout", "negative", True, "timeout"),
        ("faulty_drive_followup", "negative", True, "drive_fault"),
        ("expired_prediction", "negative", True, "stale"),
        ("between_writes", "negative", True, "between_writes"),
        ("expired_pika_target", "negative", True, "stale_pika"),
        ("partial_can_write", "negative", True, "partial_can"),
    ]
    results = {}
    for name, key, close, mode in cases:
        args = dict(depot=depot, case=case_archive[key], bounds=tuple(metadata[key]["bounds_mm"]),
                    profile=profile, close=close, mode=mode)
        previous = drive(station, trace_enabled=False, **args)
        current = drive(destination, trace_enabled=True, **args)
        assert previous[:2] == current[:2], name
        results[name] = dict(case_evidence(current[2]), failure=current[0])
    assert results["archived_negative"]["outcome"] == "recovered" and len(results["archived_negative"]["arm_frame_send_ms"]) == 3
    assert results["archived_double_zero"]["outcome"] == "stop" and not results["archived_double_zero"]["arm_frame_send_ms"]
    assert results["negative_with_close_intent"]["pika_target_send_ms"]
    assert results["review_timeout"]["review_end_ms"] >= 25
    assert all(not results[name]["pika_target_send_ms"] for name in ("expired_prediction", "expired_pika_target", "partial_can_write"))
    assert len(results["partial_can_write"]["arm_frame_send_ms"]) == 1
    archive = check_archive_capacity(case_archive["negative"], destination, depot)
    return dict(candidate_sha256=candidate_hashes, source_sha256=deployed["changes"], stop_logic_identical=True,
                freshness_ms=100, incident_sha256={name: case["log_sha256"] for name, case in case_archive.items()},
                cases=results, archival_checks=archive)


if __name__ == "__main__":
    work, destination, *mode = sys.argv[1:]
    if mode not in ([], ["--verify-installed"]):
        raise SystemExit("Expected an optional --verify-installed flag")
    result = replay(Path(work), Path(destination), verify_installed=bool(mode))
    print(json.dumps(result, indent=2, allow_nan=False))
