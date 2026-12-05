"""Check the separation between ODE jaw predictions, virtual commands and USB feedback."""
import datetime
import hashlib
import importlib.util
import json
import statistics
import sys
from collections import Counter
from pathlib import Path


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def audit(trial, binary_path):
    spec = importlib.util.spec_from_file_location("installed_binary17", binary_path)
    binary = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(binary)
    log = trial.with_suffix(".jsonl")
    images = trial / "inputs.jsonl"
    rows = read_lines(log)
    captured = {r["stamp"]: r for r in read_lines(images) if r["mode_at_query"] == "execute"}
    header = rows[0]
    started = next(r for r in rows if r["event"] == "start")
    ended = next(r for r in rows if r["event"] == "end")
    executed = [r for r in rows if r["event"] == "prediction" and r["mode"] == "execute"]
    assert header["gripper_transport"] == {"transport": "O_RDONLY", "mode": "disabled"}
    assert header["gripper_control"]["mode"] == "six_axes_only"
    assert len(executed) == len(captured)
    virtual = binary.Binary17Preview()
    raw_openings, reported_openings, reported_current = [], [], []
    observations = Counter()
    can_ids = Counter()
    transitions = []
    for i, row in enumerate(executed):
        stamp = row["stamp"]
        pair = captured[stamp]
        assert pair["images"] == row["images"]
        assert (trial / row["images"]["scene"]).is_file()
        raw_width = row["ode_raw_target"][6]
        assert raw_width == row["p"][6]
        measured_width = row["q"][6]
        feedback = row["gripper_at_image"]
        assert feedback["width_mm"] == measured_width
        assert row["pika_target_mm"] is None and row["pika_write_sent"] is False
        assert row["sent"][6] == row["measured_at_send"][6]
        can_ids.update(hex(x) for x in row["sent_ids"])
        observed_goal = row["pika_17_preview"]
        assert virtual.observe(("execute", started["mono_ns"]), stamp, row["p"][6], measured_width) == observed_goal
        if observed_goal["virtual_goal_mm"] is not None:
            transitions.append(dict(index=i, event_t_s=(row["mono_ns"]-started["mono_ns"])/1e9,
                                    camera_t_s=(stamp-started["mono_ns"])/1e9,
                                    target_mm=observed_goal["virtual_goal_mm"],
                                    predicted_mm=raw_width, measured_mm=measured_width,
                                    previous_three_predicted_mm=[x["p"][6] for x in executed[i-2:i+1]],
                                    target_z_mm=row["spatial_target_height_mm"]))
        raw_openings.append(raw_width)
        reported_openings.extend((measured_width, row["measured_at_send"][6]))
        observations[hex(feedback["status"])] += 1
        reported_current.append(feedback["current_ma"])
    assert set(can_ids) == {"0x155", "0x156", "0x157"}
    offset = header["wall_ns"] - header["mono_ns"]
    def wall(ns):
        return datetime.datetime.fromtimestamp((ns+offset)/1e9).astimezone().isoformat(timespec="milliseconds")
    min_frame = min(range(len(executed)), key=raw_openings.__getitem__)
    first_under = next(i for i,v in enumerate(raw_openings) if v < binary.CLOSE_BELOW_MM)
    return dict(
        session=trial.name, policy=header["policy"]["version"], checkpoint_sha256=header["policy"]["sha256"],
        start=wall(started["mono_ns"]), end=wall(ended["mono_ns"]),
        duration_s=(ended["mono_ns"]-started["mono_ns"])/1e9, executed_steps=len(executed),
        predicted_open_mm=[min(raw_openings), max(raw_openings)],
        first_below_close_threshold_t_s=(executed[first_under]["mono_ns"]-started["mono_ns"])/1e9,
        min_predicted_t_s=(executed[min_frame]["mono_ns"]-started["mono_ns"])/1e9,
        close_threshold_mm=binary.CLOSE_BELOW_MM, open_threshold_mm=binary.OPEN_ABOVE_MM,
        confirmation_frames=binary.CONFIRM_FRAMES, replay_matches_all_steps=True,
        virtual_transitions=transitions, actual_pika_usb_position_writes=0,
        release_confirmation_count=sum(row["pika_17_preview"]["physical_release_confirmed"] is True for row in executed),
        sent_can_ids=can_ids, measured_open_mm=[min(reported_openings),max(reported_openings)],
        measured_open_range_mm=max(reported_openings)-min(reported_openings),
        measured_current_abs_max_ma=max(map(abs,reported_current)),
        measured_pika_status_counts=observations,
        median_frame_interval_ms=statistics.median([(b["stamp"]-a["stamp"])/1e6 for a,b in zip(executed,executed[1:])]),
        end_reason=ended["detail"],
        source_sha256={path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in (log,images,binary_path)})


if __name__ == "__main__":
    run, binary_path, out = map(Path, sys.argv[1:])
    out.write_text(json.dumps(audit(run, binary_path), ensure_ascii=False, indent=2, allow_nan=False)+"\n",
                   encoding="utf-8")
