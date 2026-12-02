"""Apply consistent opening-based grasp landmarks to archived expert and field data."""
import json
from pathlib import Path
import sys

import numpy as np


def load_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def distribution(values):
    return dict(zip(("min", "p25", "median", "p75", "max"),
                    (round(float(v), 3) for v in np.percentile(values, [0, 25, 50, 75, 100]))))


station, field, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(station))
from spatial_trial_guard import HeightLimit

rows = load_rows(field)
assert rows[-1]["event"] == "end"
profile = json.loads((station / "profiles.json").read_bytes())[field.stem.split("_", 3)[-1]]
cache = station.parent / profile["dataset"]
metadata = json.loads((cache / "metadata.json").read_bytes())
assert metadata["manifest_sha256"] == profile["manifest"] and len(metadata["episodes"]) == 74
fk = HeightLimit({"alignment": {"spatial_envelope": profile["safety_envelope"]}})


def heights(q):
    poses = fk.flange(np.rad2deg(np.asarray(q, dtype=np.float64)[..., :6]))
    return poses[..., 2, 3] + poses[..., 2, :3] @ fk.tip


state = np.load(cache / "state.npy", mmap_mode="r")
command = np.load(cache / "command.npy", mmap_mode="r")
close_z, contact_z = [], []
for episode in metadata["episodes"]:
    rg = slice(episode["start"], episode["stop"])
    q, w = state[rg], command[rg, 6]
    crossings = np.flatnonzero((w[:-1] > 55) & (w[1:] <= 55))
    if not len(crossings):
        assert w[0] <= 55 and w.min() < 49
        continue
    close = crossings[0] + 1
    contact = next(i for i in range(max(0, close - 6), len(q) - 2) if np.all(q[i:i+3, 6] <= 49))
    close_z.append(heights(q[close]))
    contact_z.append(heights(q[contact]))

dispatch = [r for r in rows if r.get("mode") == "execute" and "sent" in r]
queries = [r for r in load_rows(field.with_suffix("") / "inputs.jsonl") if r["mode_at_query"] == "execute"]
stop_ns = next(r["stop_requested_ns"] for r in rows if r["event"] == "pika_stop_trace")
trace = load_rows(field.with_suffix("") / "pika.jsonl")
sent_ids = {r["prediction_ns"] for r in trace if r["event"] == "arm_target_sent"}
last = queries[-1]
assert last["stamp"] not in sent_ids and last["stamp"] > dispatch[-1]["stamp"]
assert abs(heights(dispatch[-1]["sent"]) - dispatch[-1]["spatial_target_height_mm"]) < 1e-6
z = float(heights(last["q"]))
z_median = np.median(close_z)
field_heights = heights([r["q"] for r in queries])
above = np.flatnonzero(field_heights > z_median)
first_low = int(above[-1]) + 1 if above.size else 0
assert first_low < len(queries)
out = dict(training_episodes=len(metadata["episodes"]), expert_episodes_with_both_landmarks=len(close_z),
           excluded_without_downward_crossing=len(metadata["episodes"])-len(close_z), expert_close_onset_z_mm=distribution(close_z),
           expert_contact_proxy_z_mm=distribution(contact_z), field_z_mm=z,
           experts_closed_at_or_above_field_z=sum(bool(v >= z) for v in close_z),
           experts_met_contact_proxy_at_or_above_field_z=sum(bool(v >= z) for v in contact_z),
           last_sent_target_z_mm=dispatch[-1]["spatial_target_height_mm"],
           last_dispatched_width_mm=dispatch[-1]["sent"][6], last_model_width_mm=last["p"][6],
           last_model_result_before_stop_ms=(stop_ns - last["predicted_ns"]) / 1e6,
           last_image_pair_before_stop_ms={role: (stop_ns - v["host_monotonic_ns"]) / 1e6
                                           for role, v in last["cameras"].items()},
           last_model_result_dispatched=False, field_raw_predictions=len(queries), field_dispatches=len(dispatch),
           observed_ms_continuously_at_or_below_expert_median_z=(last["stamp"]-queries[first_low]["stamp"])/1e6,
           last_low_segment_observations=len(queries)-first_low,
           min_model_width_mm=min(r["p"][6] for r in queries), min_sent_width_mm=min(r["sent"][6] for r in dispatch),
           expert_close_command_mm=55, expert_contact_proxy_feedback_mm=49,
           model_goals_at_or_below_55mm=sum(r["p"][6] <= 55 for r in queries),
           sent_goals_at_or_below_55mm=sum(r["sent"][6] <= 55 for r in dispatch))
output.write_text(json.dumps(out, indent=2) + "\n")
