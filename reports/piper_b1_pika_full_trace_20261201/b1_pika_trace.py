"""In-memory B1 feedback and dispatch trace, archived after STOP."""

import base64
from heapq import merge
import json
import math
import os


def feedback_fields(row):
    stamp, width, voltage, status = row
    return dict(rx_ns=round(stamp * 1e9),
                width_mm=width if width is not None and math.isfinite(width) else None,
                voltage_v=voltage if voltage is not None and math.isfinite(voltage) else None,
                status=status)


class PikaTrace:
    MAX_READS = 32768
    MAX_RAW_BYTES = 16 * 1024 * 1024

    def __init__(self, clock):
        self.clock = clock
        self.start_ns = clock.monotonic_ns()
        self.reads = []
        self.raw_bytes = 0
        self.dropped_reads = 0
        self.dropped_bytes = 0
        self.events = []
        self.pending_review = None
        self.review_number = 0
        self.record("pika_trace_start", self.start_ns, schema=1, clock="CLOCK_MONOTONIC")

    def record(self, event, stamp=None, **fields):
        stamp = self.clock.monotonic_ns() if stamp is None else stamp
        self.events.append(dict(event=event, mono_ns=stamp, **fields))

    def usb_read(self, stamp, data, rows, currents, frames):
        if stamp < self.start_ns:
            return
        if self.dropped_reads or len(self.reads) >= self.MAX_READS or self.raw_bytes + len(data) > self.MAX_RAW_BYTES:
            self.dropped_reads += 1
            self.dropped_bytes += len(data)
            return
        self.reads.append((stamp, bytes(data), list(zip(rows, currents, frames))))
        self.raw_bytes += len(data)

    def review_start(self, kind, bad, deadline):
        if self.pending_review is not None:
            return
        self.review_number += 1
        self.pending_review = dict(review_id=self.review_number, followup=None)
        self.record("pika_review_start", review_id=self.review_number, kind=kind,
                    deadline_ns=round(deadline * 1e9), abnormal=feedback_fields(bad))

    def review_followup(self, row):
        self.pending_review["followup"] = feedback_fields(row)

    def review_end(self, outcome, *, stamp=None, reason=None):
        if self.pending_review is None:
            return
        self.record("pika_review_end", stamp, outcome=outcome, reason=reason, **self.pending_review)
        self.pending_review = None

    def write(self, path, stop_ns, detail, arm_stop_sent):
        if stop_ns is not None:
            self.review_end("stop", stamp=stop_ns, reason=detail)
            self.record("stop_requested", stop_ns, can_sent=arm_stop_sent,
                        arm_ack="已收到从臂 STOP 反馈" in detail, pika_disabled="Pika 已反馈失能" in detail,
                        detail=detail)
        else:
            self.review_end("closed", reason=detail)
        self.record("pika_trace_end", recorded_reads=len(self.reads), recorded_bytes=self.raw_bytes,
                    dropped_reads=self.dropped_reads, dropped_bytes=self.dropped_bytes,
                    complete=self.dropped_reads == 0)

        # Merge after detaching the USB reader. Each underlying stream is ordered.
        def reads():
            for sequence, (stamp, data, frames) in enumerate(self.reads):
                yield dict(event="pika_usb_read", mono_ns=stamp, sequence=sequence,
                           raw_b64=base64.b64encode(data).decode("ascii"),
                           frames=[dict(feedback_fields(row), current_ma=current,
                                        raw_b64=base64.b64encode(raw).decode("ascii"))
                                   for row, current, raw in frames])

        ordered = merge(reads(), sorted(self.events, key=lambda row: row["mono_ns"]),
                        key=lambda row: row["mono_ns"])
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as out:
            for row in ordered:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


class ArmTargetReceipt(list):
    """The existing SDK adapter appends an ID only after a successful CAN write."""

    def __init__(self, trace, prediction_ns, target):
        super().__init__()
        self.trace = trace
        self.prediction_ns = prediction_ns
        self.joints_mdeg = [round(math.degrees(joint) * 1000) for joint in target[:6]]

    def append(self, can_id):
        super().append(can_id)
        self.trace.record("arm_target_sent", prediction_ns=self.prediction_ns, can_id=can_id,
                          joints_mdeg=self.joints_mdeg)
