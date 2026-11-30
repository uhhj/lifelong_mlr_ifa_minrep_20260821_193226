"""Read archived B1 logs and hash the installed sources. No device interfaces."""

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ms(ns):
    return round(ns / 1_000_000, 3)


def review(work, name):
    folder = work / "policy_runs" / name
    logfile, index = folder.with_suffix(".jsonl"), folder / "inputs.jsonl"
    events, images = rows(logfile), rows(index)
    header = events[0]
    start = next(r for r in events if r["event"] == "gripper_stable")["mono_ns"]
    stop = next(r for r in events if r["event"] == "pika_stop_trace")
    stop_ns = stop["stop_requested_ns"]
    offset = header["wall_ns"] - header["mono_ns"]
    local_time = datetime.fromtimestamp((start + offset) / 1e9, timezone(timedelta(hours=8)))
    actual = [r for r in events if r.get("mode") == "execute" and r.get("sent")]
    sent = {r["stamp"] for r in actual}
    archived = {r["stamp"]: r for r in images}
    assert all(archived[r["stamp"]]["images"] == r["images"] for r in actual)

    timing = None
    tail = next((r for r in images if actual[-1]["stamp"] < r["stamp"] <= stop_ns
                 and r["mode_at_query"] == "execute"), None)
    if tail:
        stamp = tail["stamp"]
        paths = {folder / rel for rel in tail["images"].values()}
        last_write = max(path.stat().st_mtime_ns for path in paths) - offset
        last_ten = [ms((folder / r["images"]["model"]).stat().st_mtime_ns - offset - r["stamp"])
                    for r in actual[-10:]]
        timing = dict(inference_from_sample_ms=ms(tail["predicted_ns"] - stamp),
                      last_image_mtime_from_sample_ms=ms(last_write - stamp),
                      index_mtime_from_sample_ms=ms(index.stat().st_mtime_ns - offset - stamp),
                      stop_from_sample_ms=ms(stop_ns - stamp),
                      last_ten_median_image_mtime_ms=median(last_ten),
                      last_ten_max_image_mtime_ms=max(last_ten),
                      camera_skew_ms=ms(tail["skew_ns"]),
                      distinct_history=len(set(tail["history"])),
                      image_file_count=len(paths), image_formats=sorted({path.suffix for path in paths}),
                      image_bytes=sum(path.stat().st_size for path in paths),
                      camera_sequence_steps={k: v["sequence"] - archived[actual[-1]["stamp"]]["cameras"][k]["sequence"]
                                             for k, v in tail["cameras"].items()},
                      undispatched=stamp not in sent)

    feedback = stop["frames"]
    zeros = [i for i, f in enumerate(feedback) if f["width_mm"] == 0]
    zero_trace = []
    if zeros:
        neighbors = [zeros[0] - 1, *zeros, zeros[-1] + 1]
        assert neighbors[0] >= 0 and neighbors[-1] < len(feedback)
        for i in neighbors:
            item = feedback[i]
            raw = json.loads(item["usb_frame"])
            motor, status = raw["motor"], raw["motorstatus"]
            assert float(status["Voltage"]) == item["voltage_v"]
            zero_trace.append(dict(from_stop_ms=ms(item["rx_ns"] - stop_ns),
                                   width_mm=round(item["width_mm"], 5), raw_position=motor["Position"],
                                   current_ma=motor["Current"], speed=motor["Speed"],
                                   voltage_v=item["voltage_v"], status=status["Status"]))
    end = events[-1]["detail"]
    return dict(start_beijing=local_time.isoformat(timespec="milliseconds"),
                profile_sha256=header["policy"]["sha256"],
                session_files_sha256={"log": sha(logfile), "index": sha(index)},
                end=end, dispatched=len(sent), timing=timing,
                last_command_from_stop_ms=ms(actual[-1]["send_started_ns"] - stop_ns),
                width_commands=sum(r.get("pika_target_mm") is not None for r in actual),
                width_bounds_mm=stop.get("bounds_mm"), usb_zero_count=len(zeros), zero_trace=zero_trace,
                stop_results={"arm_stop_ack": "已收到从臂 STOP 反馈" in end,
                              "pika_disable_ack": "Pika 已反馈失能" in end})


def journal_check():
    request = ["journalctl", "-k", "--since", "2026-11-28 06:31:40 UTC", "--until",
               "2026-11-28 06:32:10 UTC", "--no-pager", "-q", "-o", "json"]
    result = subprocess.run(request, capture_output=True, text=True, timeout=6, check=False)
    messages = [json.loads(line).get("MESSAGE", "") for line in result.stdout.splitlines()
                if line.startswith("{")]
    indicators = ("ttyusb", "ch341", "usb disconnect", "reset full-speed usb", "reset high-speed usb")
    return dict(exit_code=result.returncode, records=len(messages),
                serial_event_count=sum(any(k in str(msg).lower() for k in indicators) for msg in messages),
                permission_warning="permission" in result.stderr.lower() or "not seeing" in result.stderr.lower())


def main():
    work = Path(sys.argv[1])
    live = work / "piper_test_console_pika_b1_full_v1"
    names = ("runner.py", "capture.py", "b1_gripper.py", "manual_sdk.py", "b1_alignment_gate.py",
             "b1_placement.py", "profiles.json", "ode_wrist_alignment.py")
    recorded = {n: sha(live / n) for n in names if (live / n).is_file()}
    source = {n: (live / n).read_text(encoding="utf8") for n in names[:4]}
    live_checks = dict(archive_waits_for_writer="paths = pending.result()" in source["capture.py"],
                       dispatch_after_archive=0 <= source["runner.py"].find("archive.predict(")
                       < source["runner.py"].find('send(link,dict(op="predict"'),
                       dispatch_100ms="FRESH_NS = 100_000_000" in source["runner.py"],
                       fixed_b1_uses_native_usb="gripper = B1Gripper()" in source["runner.py"],
                       native_usb_guard_called="checked_feedback(" in source["b1_gripper.py"],
                       arm_stop_before_trace=0 <= source["runner.py"].rfind("arm.stop()")
                       < source["runner.py"].find('event="pika_stop_trace"'))
    print(json.dumps(dict(live_hashes=recorded, live_source_checks=live_checks,
                          trials=[review(work, name) for name in sys.argv[2:]], kernel_journal=journal_check()),
                     indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
