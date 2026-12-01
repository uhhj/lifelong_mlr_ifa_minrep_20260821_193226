"""Cross-check a field run's full Pika trace with its policy dispatch log."""

import base64
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys


ZONE = timezone(timedelta(hours=8))
MOTOR = re.compile(rb'\{\s*"motor"\s*:\s*\{[^{}]*\}\s*,\s*"motorstatus"\s*:\s*\{[^{}]*\}\s*\}')


def ms(ns):
    return round(ns / 1e6, 6)


def wall(ns):
    return datetime.fromtimestamp(ns / 1e9, ZONE).isoformat(timespec="milliseconds")


def unpack(file):
    data = base64.b64decode(file["base64"], validate=True)
    assert len(data) == file["bytes"] and hashlib.sha256(data).hexdigest() == file["sha256"]
    assert data.endswith(b"\n")
    return [json.loads(line) for line in data.splitlines()]


def event_rows(rows, event):
    return [row for row in rows if row["event"] == event]


def frame_key(frame):
    return tuple(frame[key] for key in ("rx_ns", "width_mm", "voltage_v", "status"))


def usb_integrity(reads, frames):
    data = b"".join(base64.b64decode(row["raw_b64"], validate=True) for row in reads)
    packets = [base64.b64decode(frame["raw_b64"], validate=True) for frame in frames]
    reparsed = list(MOTOR.finditer(data))
    extracted = [match.group() for match in reparsed]
    assert extracted
    prefix = data[:reparsed[0].start()].rstrip(b"\r\n")
    partial_at_start = bool(prefix and len(prefix) < len(packets[0]) and packets[0].endswith(prefix)
                            and extracted == packets[1:])
    assert extracted == packets or partial_at_start
    tail = data[reparsed[-1].end():].strip()
    return dict(read_bytes=len(data), reconstructed_frames=len(extracted), carried_in_first_frame=partial_at_start,
                trailing_unparsed_bytes=len(tail), trailing_partial_motor=bool(re.match(rb'\{\s*"motor"\s*:', tail)))


def crosscheck_targets(main, trace):
    arm = event_rows(trace, "arm_target_sent")
    pika = event_rows(trace, "pika_target_write_start")
    pika_ends = event_rows(trace, "pika_target_write_end")
    writes = [row for row in pika_ends if row["outcome"] == "sent"]
    grouped = defaultdict(list)
    for row in arm:
        grouped[row["prediction_ns"]].append(row)
    sent = [row for row in main if row.get("sent") is not None]
    interrupted = event_rows(main, "send_interrupted")
    assert set(grouped) == {row["stamp"] for row in sent + interrupted if row.get("sent_ids")}
    for row in sent + interrupted:
        rec = grouped[row["stamp"]]
        q = row["sent"] if row.get("sent") is not None else row["attempted"]
        assert [r["can_id"] for r in rec] == row["sent_ids"]
        assert all(r["joints_mdeg"] == [round(math.degrees(value) * 1000) for value in q[:6]] for r in rec)
        assert all(r["mono_ns"] >= row["send_started_ns"] for r in rec)
        if row.get("sent") is not None:
            assert all(r["mono_ns"] <= row["send_finished_ns"] for r in rec)
    assert Counter((r["prediction_ns"], r["goal_mm"]) for r in pika) == Counter(
        (r["prediction_ns"], r["goal_mm"]) for r in pika_ends)
    assert Counter((r["prediction_ns"], r["goal_mm"]) for r in writes) == Counter(
        (r["stamp"], r["pika_target_mm"]) for r in sent if r["pika_target_mm"] is not None)
    return arm, pika, writes, len(sent), len(interrupted)


def review_intervals(trace, frames, logged_frames, arm, pika, writes, stop_ns, offset):
    begins = event_rows(trace, "pika_review_start")
    ends = {row["review_id"]: row for row in event_rows(trace, "pika_review_end")}
    assert len(begins) == len(ends) == len(event_rows(trace, "pika_review_end"))
    reviews = []
    for start in begins:
        end = ends[start["review_id"]]
        bad = start["abnormal"]
        origin, lo, hi = bad["rx_ns"], start["mono_ns"], end["mono_ns"]
        assert origin <= lo <= hi <= stop_ns
        assert abs(start["deadline_ns"] - origin - 25_000_000) <= 1
        previous_usb = next((f for f in reversed(frames) if f["rx_ns"] < origin), None)
        assert frame_key(bad) in logged_frames
        followup = end["followup"]
        if followup is not None:
            assert origin <= followup["rx_ns"] <= hi and frame_key(followup) in logged_frames
        before = [r["mono_ns"] for r in arm if r["mono_ns"] < origin]
        after = [r["mono_ns"] for r in arm if hi <= r["mono_ns"] < stop_ns]
        reviews.append(dict(kind=start["kind"], abnormal_at_beijing=wall(origin + offset),
                            abnormal_width_mm=bad["width_mm"], voltage_v=bad["voltage_v"], status=bad["status"],
                            previous_width_mm=previous_usb["width_mm"] if previous_usb else None,
                            start_after_abnormal_ms=ms(lo - origin),
                            followup_after_abnormal_ms=ms(followup["rx_ns"] - origin) if followup else None,
                            followup_width_mm=followup["width_mm"] if followup else None,
                            end_after_abnormal_ms=ms(hi - origin), waiting_ms=ms(hi - lo), outcome=end["outcome"],
                            arm_frames_during_wait=sum(lo <= r["mono_ns"] < hi for r in arm),
                            arm_frames_between_abnormal_and_verdict=sum(origin <= r["mono_ns"] < hi for r in arm),
                            pika_writes_started_during_wait=sum(lo <= r["mono_ns"] < hi for r in pika),
                            pika_writes_sent_during_wait=sum(lo <= r["mono_ns"] < hi for r in writes),
                            last_arm_frame_before_abnormal_ms=ms(before[-1] - origin) if before else None,
                            first_arm_frame_after_abnormal_ms=ms(after[0] - origin) if after else None,
                            first_arm_frame_after_verdict_ms=ms(after[0] - hi) if after else None,
                            arm_frames_after_verdict_before_stop=len(after), stop_after_verdict_ms=ms(stop_ns - hi)))
    return reviews


def audit(bundle, expected_files):
    capture = bundle["capture"]
    assert capture["all_sources_predate_run"] and capture["source_hashes"] == expected_files
    main, trace = unpack(capture["main"]), unpack(capture["trace"])
    [ref] = event_rows(main, "pika_full_trace")
    assert ref["file"] == capture["run"] + "/pika.jsonl"
    assert main[-1]["event"] == "end" and main[0]["task"].startswith("B1-")
    [stable] = event_rows(main, "gripper_stable")
    [tail] = event_rows(main, "pika_stop_trace")
    [start] = event_rows(trace, "pika_trace_start")
    [stop] = event_rows(trace, "stop_requested")
    [end] = event_rows(trace, "pika_trace_end")
    start_ns, stop_ns, end_ns = (r["mono_ns"] for r in (start, stop, end))
    assert start["clock"] == "CLOCK_MONOTONIC" and start["schema"] == 1
    assert trace[0] == start and trace[-1] == end and start_ns < stable["mono_ns"] < stop_ns < end_ns <= main[-1]["mono_ns"]
    assert all(a["mono_ns"] <= b["mono_ns"] for a, b in zip(trace, trace[1:]))
    assert tail["stop_requested_ns"] == stop_ns and main[-1]["detail"] == stop["detail"]

    reads = event_rows(trace, "pika_usb_read")
    assert end["complete"] and ref["dropped_reads"] == end["dropped_reads"] == end["dropped_bytes"] == 0
    assert len(reads) == end["recorded_reads"] and [row["sequence"] for row in reads] == list(range(len(reads)))
    frames = [frame for row in reads for frame in row["frames"]]
    integrity = usb_integrity(reads, frames)
    assert integrity["read_bytes"] == end["recorded_bytes"]
    logged_frames = {frame_key(frame) for frame in frames}
    assert all(frame_key(frame) in logged_frames for frame in tail["frames"])
    available = [f["width_mm"] for f in frames if f["width_mm"] is not None]
    positive = [w for w in available if w > 0]
    arm, pika, writes, dispatches, interrupted = crosscheck_targets(main, trace)
    offset = main[0]["wall_ns"] - main[0]["mono_ns"]
    reviews = review_intervals(trace, frames, logged_frames, arm, pika, writes, stop_ns, offset)
    return dict(run=capture["run"], observed_at_beijing=bundle["observed_at"],
                execution_start_beijing=wall(stable["mono_ns"] + offset), stop_at_beijing=wall(stop_ns + offset),
                execution_ms=ms(stop_ns - stable["mono_ns"]), trace_ms=ms(end_ns - start_ns),
                hashes={name: capture[name]["sha256"] for name in ("main", "trace")}, installed_hashes=expected_files,
                archive=dict(complete=end["complete"], reads=len(reads), motor_frames=len(frames),
                             dropped_reads=end["dropped_reads"], dropped_bytes=end["dropped_bytes"],
                             max_motor_frame_gap_ms=ms(max(b["rx_ns"] - a["rx_ns"] for a, b in zip(frames, frames[1:]))),
                             **integrity),
                feedback=dict(negative_frames=sum(w < 0 for w in available), zero_frames=sum(w == 0 for w in available),
                              incomplete_motor_frames=sum(None in (f["width_mm"], f["voltage_v"], f["status"]) for f in frames),
                              positive_width_range_mm=[min(positive), max(positive)]),
                dispatch=dict(arm_targets=dispatches, arm_can_frames=len(arm), pika_targets=len(writes), interrupted=interrupted),
                reviews=reviews, end=dict(outcome=main[-1]["outcome"], detail=stop["detail"],
                                         arm_stop_ack=stop["arm_ack"], pika_disabled=stop["pika_disabled"]))


if __name__ == "__main__":
    manifest = Path(__file__).parents[1] / "piper_b1_pika_full_trace_deploy_20261201" / "evidence.json"
    expected = json.loads(manifest.read_bytes())["changed_files"]
    result = audit(json.loads(Path(sys.argv[1]).read_bytes()), expected)
    print(json.dumps(result, indent=2, allow_nan=False))
