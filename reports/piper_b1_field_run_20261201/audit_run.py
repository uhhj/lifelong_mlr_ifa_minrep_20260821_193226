"""Read the latest B1 execution logs and aligned input index from the archive."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


TZ = timezone(timedelta(hours=8))


def read(path):
    data = path.read_bytes() if path.is_file() else b""
    data = data[:data.rfind(b"\n") + 1]
    return [json.loads(line) for line in data.splitlines()], hashlib.sha256(data).hexdigest()


def ms(delta):
    return round(delta / 1e6, 3)


def beijing(ns):
    return datetime.fromtimestamp(ns / 1e9, TZ).isoformat(timespec="milliseconds")


def metric(values):
    return {"min": round(min(values), 4), "median": round(statistics.median(values), 4),
            "p95": round(sorted(values)[math.ceil(.95 * len(values)) - 1], 4), "max": round(max(values), 4)} if values else None


def locate(work):
    recent = []
    newest = None
    for path in sorted((work / "policy_runs").glob("*.jsonl"), key=lambda f: f.stat().st_mtime_ns, reverse=True)[:16]:
        rows, sha = read(path)
        if not rows:
            continue
        first = rows[0]
        sent = [r for r in rows if r.get("event") == "prediction" and r.get("sent")]
        noteworthy = [dict(event=r["event"], detail=r.get("detail"), outcome=r.get("outcome"),
                          at=beijing(r["mono_ns"]-first["mono_ns"]+first["wall_ns"]) if r.get("mono_ns") else None)
                      for r in rows if r.get("event") in {"start_clicked", "start_confirmed", "start_rejected", "start",
                                                         "gripper_stable", "target_guard_fault", "send_interrupted", "end"}]
        recent.append(dict(run=path.stem, start=beijing(first["wall_ns"]),
                           profile=first.get("task"), height_preview=bool(first.get("b1_relative_height_preview_only")),
                           sent=len(sent), notable=noteworthy))
        if newest is None and (sent or any(r["event"] == "start" for r in noteworthy)):
            newest = path, rows, sha
    return recent, newest


def stop_feedback(stop, goal_count):
    if not stop:
        return None
    when = stop["stop_requested_ns"]
    frames = stop.get("frames", [])
    tail = []
    for frame in frames:
        if frame["rx_ns"] < when - 80_000_000:
            continue
        try:
            packet = json.loads(frame["usb_frame"])
            motor = packet.get("motor", {})
        except (ValueError, TypeError):
            motor = {}
        tail.append(dict(at_ms=ms(frame["rx_ns"]-when), width_mm=frame.get("width_mm"),
                         current_ma=frame.get("current_ma"), speed=motor.get("Speed"),
                         position=motor.get("Position"), voltage_v=frame.get("voltage_v"), status=frame.get("status")))
    values = [r["width_mm"] for r in frames if r.get("width_mm") is not None]
    return dict(width_mm=metric(values), count=len(frames), zeros=sum(w==0 for w in values),
                jumps_ge_10mm=sum(abs(a-b)>=10 for a,b in zip(values, values[1:])),
                goal_count=goal_count, bounds_mm=stop.get("bounds_mm"), near_stop=tail)


def execution(path, rows, sha):
    header = rows[0]
    offset = header["wall_ns"] - header["mono_ns"]
    sent = [r for r in rows if r.get("event") == "prediction" and r.get("sent")]
    preview = [r for r in rows if r.get("event") == "prediction" and not r.get("sent")]
    stops = [r for r in rows if r.get("event") == "pika_stop_trace"]
    stop = stops[-1] if stops else None
    start = next((r["mono_ns"] for r in rows if r.get("event") == "gripper_stable"),
                 next((r["mono_ns"] for r in rows if r.get("event") == "start"), header["mono_ns"]))
    off = stop["stop_requested_ns"] if stop else rows[-1]["mono_ns"]
    folder = path.parent / header.get("capture_dir", path.stem)
    inputs, index_sha = read(folder / "inputs.jsonl")
    by_stamp = {r["stamp"]: r for r in inputs}
    table, goals, links, tracks, altered = [], [], [], [], []
    streak = 0
    last_stamp = None
    for idx, row in enumerate(sent):
        stamp = row["stamp"]
        align = row.get("grasp_alignment", {})
        aligned = align.get("aligned") is True
        if last_stamp is not None and stamp - last_stamp > 50_000_000:
            streak = 0
        streak = streak + 1 if aligned else 0
        last_stamp = stamp
        goal = row.get("pika_target_mm")
        if goal is not None:
            goals.append(dict(idx=idx, at_ms=ms(stamp-start), goal_mm=goal,
                              observed_before_mm=row.get("measured_at_send", row["q"])[-1], phase=row.get("gripper_phase")))
        archive = by_stamp.get(stamp)
        if archive:
            links.append(row.get("images") == archive.get("images") and row.get("feedback_ns") == archive.get("feedback_ns"))
        q_now = row.get("measured_at_send", row["q"])
        tracks.append([math.degrees(row["sent"][j]-q_now[j]) for j in range(6)])
        altered.append(max(abs(math.degrees(row["sent"][j]-row["p"][j])) for j in range(6)))
        table.append(dict(idx=idx, stamp=stamp, at_ms=ms(stamp-start), phase=row.get("gripper_phase"),
                          width_mm=q_now[-1], predicted_width_mm=row["p"][-1], goal_mm=goal,
                          close_intent=bool(row.get("close_intent")), overhead_mm=align.get("distance_mm"),
                          wrist_box=align.get("wrist_box"), wrist_side=align.get("wrist_side"),
                          confirmed_side=align.get("confirmed_side"), aligned=aligned, streak=streak,
                          tip_xyz_mm=row.get("tip_xyz_mm"), age_ms=ms(row.get("send_started_ns",row["mono_ns"])-stamp),
                          image=row.get("images",{}).get("model"), plan=archive.get("plan") if archive else None,
                          state_deg=[round(math.degrees(v), 3) for v in q_now[:6]],
                          prediction_deg=[round(math.degrees(v), 3) for v in row["p"][:6]],
                          sent_deg=[round(math.degrees(v), 3) for v in row["sent"][:6]]))
    end = next((r for r in reversed(rows) if r.get("event") == "end"), {})
    undelivered = [r for r in inputs if r.get("mode_at_query") == "execute"
                   and (not sent or sent[-1]["stamp"] < r["stamp"]) and r["stamp"] <= off]
    next_sample = None
    if undelivered:
        r = undelivered[0]
        img = folder / r["images"]["model"]
        next_sample = dict(from_sample_to_prediction_ms=ms(r["predicted_ns"] - r["stamp"]),
                           from_sample_to_stop_ms=ms(off-r["stamp"]),
                           from_sample_to_mtime_ms=ms(img.stat().st_mtime_ns-offset-r["stamp"]) if img.is_file() else None,
                           history_unique=len(set(r["history"])), model_image=r["images"]["model"])
    describe = header.get("policy", {})
    return dict(run=path.stem, profile=header["task"], profile_hash=describe.get("sha256"), start=beijing(start+offset),
                stop=beijing(off+offset), duration_ms=ms(off-start), end=end.get("detail"), outcome=end.get("outcome"),
                preview_frames=len(preview), sent=len(sent), history_rows=len(inputs), paired_matched=sum(links),
                height_only=bool(header.get("b1_relative_height_preview_only")),
                preview_height_events=sum(r.get("event") == "b1_height_preview" for r in rows),
                phases=Counter(str(r["phase"]) for r in table), width_goals=goals, close_intent_frames=sum(r["close_intent"] for r in table),
                longest_aligned=max((r["streak"] for r in table), default=0),
                overhead_mm=metric([r["overhead_mm"] for r in table if r["overhead_mm"] is not None]),
                wrist_box_frames=sum(r["wrist_box"] is not None for r in table),
                grip_observed_mm=metric([r["width_mm"] for r in table]),
                final_tracking_max_deg=metric([max(map(abs, v)) for v in tracks]), pred_sent_difference_deg=metric(altered),
                send_age_ms=metric([r["age_ms"] for r in table]), next_sample=next_sample, stop_feedback=stop_feedback(stop,len(goals)),
                other_faults=[r for r in rows if r.get("event") in {"send_interrupted", "target_guard_fault"}],
                log_sha256=sha, input_sha256=index_sha, frames=table)


def main(work):
    recent, newest = locate(work)
    print(json.dumps(dict(observed_at=datetime.now(TZ).isoformat(), recent=recent,
                          execution=execution(*newest) if newest else None), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
