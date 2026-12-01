"""Package the trace-only changes against pinned B1 console files."""

import hashlib
import json
from pathlib import Path
import sys


def replace(text, changes):
    for before, after in changes:
        if text.count(before) != 1:
            raise ValueError(f"Expected one edit point: {before!r}")
        text = text.replace(before, after, 1)
    return text


def sdk(text):
    return replace(text, [
        ("from pika_usb import MOTOR", "from pika_usb import MOTOR\nfrom b1_pika_trace import PikaTrace"),
        ("        self.read_batches=deque(maxlen=12000)",
         "        self.read_batches=deque(maxlen=12000)\n        self.trace = None"),
        ("            self.decode_errors.extend(errors)", """            self.decode_errors.extend(errors)
            if self.trace is not None:
                self.trace.usb_read(round(stamp * 1e9), data, rows, currents, wire_frames)"""),
        ("    def motor_window(self, start_ns, end_ns=None):", """    def begin_trace(self):
        with self.lock:
            self.trace = PikaTrace(time)
            return self.trace

    def detach_trace(self):
        with self.lock:
            self.trace = None

    def motor_window(self, start_ns, end_ns=None):"""),
        ("def checked_feedback(rows, cursor, low, high, codes, recoveries=None, *, review_negative=False):",
         "def checked_feedback(rows, cursor, low, high, codes, recoveries=None, *, review_negative=False, trace=None):"),
        ("            if candidate:\n                deadline = stamp + FRAME_CONFIRM_S", """            if candidate:
                deadline = stamp + FRAME_CONFIRM_S
                kind = 'decode' if partial else 'negative' if negative else 'zero'
                if trace is not None:
                    trace.review_start(kind, row, deadline)"""),
        ("                    after = rows[i + 1]\n                    validate(after, low, high, codes)",
         """                    after = rows[i + 1]
                    if trace is not None:
                        trace.review_followup(after)
                    validate(after, low, high, codes)"""),
        ("                        kind = 'decode' if partial else 'negative' if negative else 'zero'\n"
         "                        recoveries.append(dict(kind=kind, stamp=stamp, before_mm=before[1], after_mm=after[1]))",
         """                        recoveries.append(dict(kind=kind, stamp=stamp, before_mm=before[1], after_mm=after[1]))
                        if trace is not None:
                            trace.review_end('recovered')"""),
    ])


def gripper(text):
    return replace(text, [
        ("        self.recoveries = deque(maxlen=64)",
         "        self.recoveries = deque(maxlen=64)\n        self.trace = None"),
        ("""            fresh(rows)
            codes = (0, 64) if self.enabling else (64,)
            batch, self.pending = checked_feedback(
                rows, self.cursor, *self.bounds, codes, self.recoveries, review_negative=not self.enabling)""", """            codes = (0, 64) if self.enabling else (64,)
            try:
                fresh(rows)
                batch, self.pending = checked_feedback(
                    rows, self.cursor, *self.bounds, codes, self.recoveries,
                    review_negative=not self.enabling, trace=self.trace)
            except ValueError as exc:
                if self.trace is not None:
                    self.trace.review_end('stop', reason=str(exc))
                raise"""),
        ("        self.armed = self.enabling = True\n        stamp = time.monotonic_ns()", """        self.trace = self.device.begin_trace()
        self.armed = self.enabling = True
        stamp = time.monotonic_ns()"""),
        ("                raise ValueError('Pika 反馈等待复核超时')", """                reason = 'Pika 反馈等待复核超时'
                if self.trace is not None:
                    self.trace.review_end('stop', reason=reason)
                raise ValueError(reason)"""),
        ("    def command_once(self, width, *, deadline_ns=None):",
         "    def command_once(self, width, *, deadline_ns=None, prediction_ns=None):"),
        ("""        if not self.device.set_gripper_distance(width):
            raise OSError("Pika SDK 固定开度写入失败")""", """        fields = dict(goal_mm=width, prediction_ns=prediction_ns) if self.trace is not None else None
        if fields is not None:
            self.trace.record('pika_target_write_start', **fields)
        try:
            written = self.device.set_gripper_distance(width)
        except Exception:
            if fields is not None:
                self.trace.record('pika_target_write_end', outcome='exception', **fields)
            raise
        if fields is not None:
            self.trace.record('pika_target_write_end', outcome='sent' if written else 'failed', **fields)
        if not written:
            raise OSError("Pika SDK 固定开度写入失败")"""),
        ("    def close(self):", """    def save_trace(self, path, stop_ns, detail, can_sent):
        self.device.detach_trace()
        self.trace.write(path, stop_ns, detail, can_sent)

    def close(self):"""),
    ])


def runner(text):
    return replace(text, [
        ("from b1_finish import B1Finish", "from b1_finish import B1Finish\nfrom b1_pika_trace import ArmTargetReceipt"),
        ("""            if "images" in msg:
                dispatch=dict(measured_at_send_ns=measured_ns,send_started_ns=time.monotonic_ns(),sent_ids=[])""", """            trace = self.gripper.trace if self.aligned_b1 else None
            receipts = ArmTargetReceipt(trace, stamp, target) if trace is not None else []
            if "images" in msg:
                dispatch=dict(measured_at_send_ns=measured_ns,send_started_ns=time.monotonic_ns(),sent_ids=receipts)"""),
        ("                self.arm.command(target, dispatch[\"sent_ids\"] if self.interrupted_send else [])",
         "                self.arm.command(target, receipts)"),
        ("                        self.gripper.command_once(goal, deadline_ns=stamp+FRESH_NS)",
         "                        self.gripper.command_once(goal, deadline_ns=stamp+FRESH_NS, prediction_ns=stamp)"),
        ("            if session.interrupted_send: log(session.interrupted_send)", """            if session.aligned_b1 and gripper.trace is not None:
                trace_path = path.with_suffix("") / "pika.jsonl"
                try:
                    trace_path.parent.mkdir(mode=0o700, exist_ok=True)
                    gripper.save_trace(trace_path, stop_at if was_active else None, result,
                                       can_sent if was_active else False)
                except Exception as exc:
                    result += f"；保存整轮 Pika 反馈失败：{exc}"
                else:
                    log(dict(event="pika_full_trace", file=trace_path.relative_to(path.parent).as_posix(),
                             dropped_reads=gripper.trace.dropped_reads))
            if session.interrupted_send: log(session.interrupted_send)"""),
    ])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def build(source, destination, installed):
    edits = {"manual_sdk.py": sdk, "b1_gripper.py": gripper, "runner.py": runner}
    if set(installed) != set(edits):
        raise ValueError("Expected the previous B1 deployment manifest")
    files = {"b1_pika_trace.py": Path(__file__).with_name("b1_pika_trace.py").read_bytes()}
    for name, edit in edits.items():
        data = (source / name).read_bytes()
        if sha(data) != installed[name]:
            raise ValueError(f"Baseline hash mismatch for {name}")
        files[name] = edit(data.decode("utf-8")).encode("utf-8")
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        compile(data, name, "exec")
        (destination / name).write_bytes(data)
    return {name: sha(data) for name, data in files.items()}


if __name__ == "__main__":
    baseline, output, manifest = map(Path, sys.argv[1:])
    print(json.dumps(build(baseline, output, json.loads(manifest.read_bytes())["changes"]), indent=2))
