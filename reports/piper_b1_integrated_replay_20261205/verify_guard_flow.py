"""Exercise the deployed guard with a fake CAN endpoint and a local pseudoterminal."""
from collections import Counter
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import pty
import select
import socket
import sys
import tempfile
import termios
import threading
import time
import tty
from types import SimpleNamespace
from unittest.mock import patch


POSE = [math.radians(a) for a in (0, 53.35, -41.26, 0, 69.9, 0)]


def pseudo_port(stack):
    master, slave = pty.openpty()
    stack.callback(os.close, master)
    stack.callback(os.close, slave)
    tty.setraw(slave)
    params = termios.tcgetattr(slave)
    params[4:6] = [termios.B460800, termios.B460800]
    termios.tcsetattr(slave, termios.TCSANOW, params)
    port = os.ttyname(slave)
    assert port.startswith("/dev/pts/")
    return master, port


class VirtualCAN:
    version = "offline"

    def __init__(self, stack, events, fault):
        self.receiver, peer = socket.socketpair()
        stack.callback(peer.close)
        self.events = events
        self.q = POSE[:]
        self.stopped = False
        self.fault = fault

    def close(self):
        self.receiver.close()

    def drain(self, state, *, after_stop=False):
        now = time.monotonic_ns() - 300_000
        is_stop = self.stopped and self.fault != "no_stop_ack"
        if not is_stop or not (state.status and state.status[1][1] == 1):
            if is_stop:
                self.events.append((now, "can_stop_ack", None))
        state.status = now, bytes((1, int(is_stop), 1, 0, 1, 0, 0, 0))
        state.joints.append((now, now - 200_000, self.q[:]))
        for cid in range(0x261, 0x267):
            state.drives[cid] = (now, 0 if self.fault == "axes_disabled" else 0x40)

    def start_joint_mode(self):
        self.events.append((time.monotonic_ns(), "can_mode", None))

    def command(self, target, receipt):
        self.events.append((time.monotonic_ns(), "can_goal", list(target[:6])))
        self.q = target[:6]
        receipt.extend([0x155, 0x156, 0x157])

    def stop(self):
        self.events.append((time.monotonic_ns(), "can_stop", None))
        self.stopped = True


class VirtualPika:
    def __init__(self, backend, master, events, fault):
        self.backend = backend
        self.master = master
        self.events = events
        self.fault = fault
        self.quit = threading.Event()
        self.enabled = False
        self.enable_at = None
        self.inject = None
        self.width = self.goal = 64.74171465327086 if fault == "opening" else 66.

    def packet(self, wire):
        backend = self.backend
        stamp = time.monotonic_ns()
        if wire == backend.CURRENT:
            self.events.append((stamp, "usb_current", None))
        elif wire == backend.ON:
            self.events.append((stamp, "usb_on", None))
            if self.fault != "no_enable_ack":
                self.enable_at = stamp + 117_000_000
        elif wire == backend.OFF:
            self.events.append((stamp, "usb_off", None))
            self.enable_at = None
            self.enabled = False
            self.goal = self.width
        else:
            goal = next(goal for goal, packet in backend.POSITION.items() if packet == wire)
            self.events.append((stamp, "usb_goal", goal))
            self.goal = goal

    def motor_angle(self, width):
        low, high = 0., 1.67
        for _ in range(22):
            middle = (low + high) / 2
            if self.backend.position_mm(middle) < width:
                low = middle
            else:
                high = middle
        return (low + high) / 2

    def stream(self):
        incoming = bytearray()
        while not self.quit.is_set():
            if select.select([self.master], [], [], .004)[0]:
                incoming.extend(os.read(self.master, 8192))
            while len(incoming) >= 7:
                self.packet(bytes(incoming[:7]))
                del incoming[:7]
            now = time.monotonic_ns()
            if self.enable_at is not None and now >= self.enable_at:
                self.enabled = True
                self.enable_at = None
                self.events.append((now, "usb_enable_ack", None))
            gap = self.goal - self.width
            step = math.copysign(min(.55, abs(gap)), gap) if self.enabled else 0.
            self.width += step
            speed = math.copysign(.55, step) if abs(step) > 1e-6 and abs(gap) > abs(step) else 0.
            angle = self.motor_angle(self.width)
            if self.inject is not None and self.enabled:
                angle = -2.68e154
                self.events.append((now, "bad_feedback", None))
                if self.inject == "single":
                    self.inject = None
            row = dict(motor=dict(Position=angle, Speed=speed, Current=0),
                       motorstatus=dict(Status="0x40" if self.enabled else "0x00",
                                        Voltage=24.2, BusCurrent=0, DriverTemp=35, MotorTemp=30))
            os.write(self.master, (json.dumps(row) + "\n").encode())


class ReplayProcess:
    """Feed archived-style query/predict messages through the real process socket."""

    def __init__(self, fd, events):
        self.link = socket.socket(fileno=os.dup(fd))
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.stopped = threading.Event()
        self.events = events
        self.delay_one_prediction = False
        self.error = None
        self.thread.start()

    def run(self):
        count = 0
        execute_at = None
        try:
            with self.link:
                while not self.stopped.is_set():
                    stamp = time.monotonic_ns()
                    self.link.send(json.dumps(dict(op="query", stamp=stamp)).encode())
                    query = json.loads(self.link.recv(8192))
                    if query["q"] is not None:
                        count += 1
                        target = query["q"][:]
                        if query["mode_at_query"] == "execute":
                            if execute_at is None:
                                execute_at = stamp
                            elapsed = (stamp - execute_at) / 1e9
                            target[0] = POSE[0] + math.radians(.35)
                            target[6] = 44. if .30 <= elapsed < 2.50 else 66.
                            if self.delay_one_prediction:
                                self.delay_one_prediction = False
                                self.events.append((time.monotonic_ns(), "delayed_prediction", None))
                                self.stopped.wait(.115)
                        self.link.send(json.dumps(dict(op="predict", stamp=stamp, q=query["q"],
                                                       p=target, full=count >= 8)).encode())
                    else:
                        count = 0
                    self.stopped.wait(max(0, .033 - (time.monotonic_ns() - stamp) / 1e9))
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            if not self.stopped.is_set():
                self.error = str(exc)

    def poll(self):
        return None if self.thread.is_alive() else 0

    def terminate(self):
        self.stopped.set()
        try:
            self.link.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def wait(self, seconds):
        self.thread.join(seconds)


def run_case(runner, backend, root, case):
    events, responses = [], []
    synced = root / "sync"
    synced.mkdir()
    fault = case if case in ("opening", "axes_disabled", "no_enable_ack", "no_stop_ack") else None
    with ExitStack() as stack:
        master, port = pseudo_port(stack)
        virtual_can = VirtualCAN(stack, events, fault)
        virtual_pika = VirtualPika(backend, master, events, fault)
        thread = threading.Thread(target=virtual_pika.stream, daemon=True)
        thread.start()
        stack.callback(thread.join, 2)
        stack.callback(virtual_pika.quit.set)
        local_endpoint, guard_endpoint = socket.socketpair(type=socket.SOCK_SEQPACKET)
        stack.callback(local_endpoint.close)
        stack.callback(guard_endpoint.close)
        local_endpoint.setblocking(False)
        worker = None

        def spawn(args, *, pass_fds, env):
            nonlocal worker
            assert args[3] == "infer" and len(pass_fds) == 1
            worker = ReplayProcess(pass_fds[0], events)
            return worker

        def guard():
            runner.guard(guard_endpoint, runner.NATIVE_SIX, "unused")

        prepared_stop = SimpleNamespace(check_path=lambda **kw: None)
        old_stop_module = sys.modules.get("stop_link")
        sys.modules["stop_link"] = prepared_stop
        if old_stop_module is None:
            stack.callback(sys.modules.pop, "stop_link", None)
        else:
            stack.callback(sys.modules.__setitem__, "stop_link", old_stop_module)
        stack.enter_context(patch.object(backend, "PORT", port))
        stack.enter_context(patch.object(runner, "AgileXArm", lambda name: virtual_can))
        stack.enter_context(patch.object(runner, "WORK", root))
        stack.enter_context(patch.object(runner, "SYNC", synced))
        stack.enter_context(patch.object(runner.subprocess, "Popen", spawn))
        errors = []

        def invoke():
            try:
                guard()
            except Exception as error:
                errors.append(str(error))

        service = threading.Thread(target=invoke, daemon=True)
        service.start()

        def send(op):
            runner.send(local_endpoint, dict(op=op))
            events.append((time.monotonic_ns(), "ui_" + op, None))

        armed = applied_fault = stopped = False
        started = time.monotonic()
        beat_at = 0.
        while time.monotonic() - started < 11 and service.is_alive():
            select.select([local_endpoint], [], [], .012)
            try:
                responses.append(runner.receive(local_endpoint))
            except BlockingIOError:
                pass
            except EOFError:
                break
            names = {name for _, name, _ in events}
            now = time.monotonic()
            if not (case == "heartbeat" and "can_goal" in names) and now >= beat_at:
                send("beat")
                beat_at = now + .10
            ready = any(row.get("ready") and not row.get("active") for row in responses)
            if not armed:
                if case == "preview_only" and ready:
                    send("close")
                    armed = True
                elif case == "confirm_without_click" and ready:
                    send("confirm")
                    armed = True
                elif case == "cancel_confirm" and ready:
                    send("start_clicked")
                    send("start_cancelled")
                    send("confirm")
                    armed = True
                elif ((case not in ("opening", "axes_disabled") and ready)
                      or (case in ("opening", "axes_disabled") and now - started > 1.3
                          and any("pred" in row for row in responses))):
                    send("start_clicked")
                    send("confirm")
                    armed = True
            if case in ("single_bad", "double_bad") and "usb_goal" in names and not applied_fault:
                virtual_pika.inject = "single" if case == "single_bad" else "repeat"
                applied_fault = True
            if case == "stale_prediction" and "can_goal" in names and not applied_fault:
                worker.delay_one_prediction = True
                applied_fault = True
            if case in ("cancel_confirm", "confirm_without_click", "opening", "axes_disabled"):
                end_now = any("error" in row for row in responses)
            elif case in ("normal", "single_bad"):
                end_now = sum(name == "usb_goal" for _, name, _ in events) == 2
            elif case == "no_stop_ack":
                end_now = "can_goal" in names
            else:
                end_now = False
            if case == "success_during_startup" and not stopped and any(row.get("active") for row in responses):
                assert "can_mode" not in names
                send("success")
                stopped = True
            if end_now and not stopped:
                send("stop")
                stopped = True
        service.join(.8)
        assert not service.is_alive(), (case, "guard timeout")
        assert not errors, (case, errors)
        assert worker is not None and worker.error is None, (case, worker.error)
        records = [json.loads(line) for line in next((root / "policy_runs").glob("*.jsonl"))
                   .read_text(encoding="utf-8").splitlines()]
        trace_files = list(root.glob("policy_runs/*/pika_binary17.jsonl"))
        trace = [json.loads(line) for line in trace_files[0].read_text(encoding="utf-8").splitlines()] if trace_files else []

    by_name = {}
    for stamp, name, val in sorted(events):
        by_name.setdefault(name, []).append((stamp, val))
    emitted = {name for name in by_name if name.startswith(("can_", "usb_"))}
    if case in ("preview_only", "confirm_without_click", "cancel_confirm", "opening", "axes_disabled"):
        assert not emitted, (case, emitted)
        assert records[-1]["outcome"] == "preview"
        observed = [row["detail"] for row in records if row["event"] == "start_rejected"]
        assert bool(observed) == (case != "preview_only"), (case, observed)
        if case == "opening":
            assert "64.74" in observed[0] and "65.35" in observed[0], observed
            assert any("64.74" in row.get("text", "") and not row.get("ready") for row in responses)
        if case == "axes_disabled":
            assert "\u516d\u8f74\u9a71\u52a8\u53cd\u9988\u672a\u5c31\u7eea" in observed[0], observed
    else:
        assert "can_stop" in emitted and "usb_off" in emitted, (case, emitted)
        assert ("can_stop_ack" in emitted) == (case != "no_stop_ack"), (case, emitted)
        assert by_name["ui_confirm"][0][0] < by_name["usb_current"][0][0]
        if case in ("no_enable_ack", "success_during_startup"):
            assert not {"can_mode", "can_goal", "usb_goal", "usb_enable_ack"} & emitted
        else:
            t = lambda name: by_name[name][0][0]
            assert t("usb_current") < t("usb_on") < t("usb_enable_ack") < t("can_mode") < t("can_goal"), (case, emitted)
            assert t("usb_on") - t("usb_current") >= 340_000_000
            assert t("can_mode") - t("usb_enable_ack") >= 100_000_000
        assert not any(ts > by_name["can_stop"][0][0] for ts, _ in by_name.get("can_goal", []))
        if case in ("normal", "single_bad"):
            assert [mm for _, mm in by_name["usb_goal"]] == [41., 66.]
            assert by_name["usb_goal"][1][0] - by_name["usb_goal"][0][0] >= 2_000_000_000
        if case == "heartbeat":
            last = by_name["ui_beat"][-1][0]
            delta = by_name["can_stop"][0][0] - last
            assert 470_000_000 <= delta <= 580_000_000, (case, delta)
        if case == "stale_prediction":
            assert "\u9884\u6d4b\u8fc7\u671f" in records[-1]["detail"], (case, records[-1])
            delay_at = by_name["delayed_prediction"][0][0]
            assert all(ts < delay_at for ts, _ in by_name["can_goal"])
        if case == "success_during_startup":
            assert records[-1]["outcome"] == "success"
        holds = [row for row in trace if row["event"] == "strict_hold"]
        if case == "single_bad":
            assert len(holds) >= 1 and any(row["event"] == "strict_hold_end" and row["recovered"] for row in trace)
        if case == "double_bad":
            assert len(holds) >= 1 and any(row.get("reason") == "consecutive invalid motor reports" for row in trace)
        for row in holds:
            begin = row["mono_ns"]
            finish = next((later["mono_ns"] for later in trace if later["mono_ns"] > begin and later["event"]
                           in ("strict_hold_end", "strict_stop")), None)
            if finish is not None:
                pending = [(name, ts) for name in ("can_goal", "usb_goal") for ts, _ in by_name.get(name, [])
                           if begin <= ts < finish]
                assert not pending, (case, "command during review", pending)
    return dict(result=records[-1]["detail"], final_outcome=records[-1]["outcome"],
                outcomes=Counter(row["event"] for row in records),
                arm_goals=len(by_name.get("can_goal", [])),
                virtual_pika_targets=[val for _, val in by_name.get("usb_goal", [])],
                can_stop_ack="can_stop_ack" in emitted,
                usb_disable_confirmed=any("Pika " in row.get("detail", "") and "\u6301\u7eed\u5931\u80fd\u5df2\u786e\u8ba4" in row.get("detail", "")
                                          for row in records),
                timeline_ms={key: round((items[0][0] - started * 1e9) / 1e6, 2)
                             for key, items in by_name.items() if key not in ("ui_beat",)})


def binary_corner_cases(binary):
    jaw = binary.Binary17()
    jaw.confirm_open_start(66.)
    for i in range(3):
        got = jaw.next_target(44., i * 30_000_000, trusted=True)
    assert got == 41.
    jaw.written(got, 60_000_000)
    for i in range(3, 6):
        assert jaw.next_target(60., i * 30_000_000, trusted=True) is None
    for i in range(6, 69):
        assert jaw.next_target(52., i * 30_000_000, trusted=True) is None
    after_neutral = jaw.next_target(52., 69 * 30_000_000, trusted=True)
    return dict(deferred_open_returned_on_neutral_frame_mm=after_neutral,
                neutral_prediction_mm=52., frames_since_open_prediction=64)


if __name__ == "__main__":
    console = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(console))
    import binary17
    import pika_binary_usb
    import runner

    cases = sys.argv[3:] or ["preview_only", "confirm_without_click", "cancel_confirm", "opening",
                            "axes_disabled", "normal", "no_enable_ack", "heartbeat", "stale_prediction", "no_stop_ack",
                            "single_bad", "double_bad", "success_during_startup"]
    results = {}
    for case in cases:
        with tempfile.TemporaryDirectory(prefix="b1-guard-replay-") as tmp:
            results[case] = run_case(runner, pika_binary_usb, Path(tmp), case)
            print(case, results[case]["result"], flush=True)
    evidence = dict(hardware_commands=0, actual_guard_socket=True, serial_transport="pseudoterminal",
                    scenarios=results, binary_corner_cases=binary_corner_cases(binary17))
    Path(sys.argv[2]).write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n", encoding="utf-8")
