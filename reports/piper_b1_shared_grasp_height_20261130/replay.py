"""Fit relative-height candidates on separate demos and replay the immutable gate."""

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

from relative_height import (LOWER_MM, MAX_ESTIMATOR_DISAGREEMENT_MM, MAX_GAP_NS, MOVING_UPPER_MM,
                             SETTLED_SPAN_MM, SETTLED_UPPER_MM, WINDOW, RelativeHeight, features, fit, vector)


TARGET = "20261120_161425_4162682"
CALIBRATION_UPPER_MM = 8.0
SETTLED_PENALTY = 80.0
SUPPLEMENT_EDGE_MAX = -.275
VARIANTS = ("wrist", "fused", "plane")
PENALTIES = (1.0, 5.0, 20.0)


def read(file):
    return json.loads(file.read_bytes())


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def label(frame, reference):
    if frame is None:
        return "missed"
    offset = frame - reference
    return "early" if offset < -8 else "late" if offset > 8 else "on_time"


def calibrate(demos):
    labeled = [(key, row, demo["contact_xyz"][2]) for key, demo in demos.items()
               for row in demo["rows"] if row["pixels"] is not None]
    ids = np.array([item[0] for item in labeled])
    order = sorted(set(ids))
    assert len(order) >= 24
    reference = np.array([row["xyz"][2] - z for _, row, z in labeled])
    near = (-4 <= reference) & (reference <= CALIBRATION_UPPER_MM)
    high = reference > 12
    variants = {}
    for variant in VARIANTS:
        f, offsets = zip(*(features(r, variant) for _, r, _ in labeled))
        x, offsets = np.array(f), np.array(offsets)
        for penalty in PENALTIES:
            predictions = np.empty(len(ids))
            for ep in order:
                subset = ids == ep
                model = fit(x[~subset], (reference - offsets)[~subset], ids[~subset], penalty)
                predictions[subset] = offsets[subset] + vector(model, x[subset])
            clear = (LOWER_MM <= predictions) & (predictions <= CALIBRATION_UPPER_MM)
            high_false = float(np.mean(clear[high]))
            near_missed = float(np.mean(~clear[near]))
            abs_error = abs(predictions - reference)
            receipt = dict(variant=variant, penalty=penalty, episodes=len(order), frames=len(ids),
                           high_frames=int(high.sum()), near_frames=int(near.sum()),
                           high_false_fraction=high_false, near_missed_fraction=near_missed,
                           median_mm=float(np.median(abs_error)), p90_mm=float(np.quantile(abs_error, .9)),
                           score=2 * high_false + near_missed)
            variants[f"{variant}_{penalty:g}"] = receipt
    # The wrist-only and fused variants both require a current, visible wooden face.
    # Keep the pose-only version as a calibration contrast.
    selected = min((r for r in variants.values() if r["variant"] != "plane"),
                   key=lambda r: (r["score"], r["median_mm"]))
    variant = selected["variant"]
    f, offsets = zip(*(features(r, variant) for _, r, _ in labeled))
    model = fit(np.array(f), reference - offsets, ids, selected["penalty"])
    x, offsets = zip(*(features(r, "wrist") for _, r, _ in labeled))
    settled = fit(np.array(x), reference - offsets, ids, SETTLED_PENALTY)
    return dict(model, variant=variant), dict(settled, variant="wrist"), dict(selected=selected, variants=variants)


def first_close(placement, rows, key):
    gate = placement()
    count, previous = 0, None
    for row in rows:
        stamp = row["stamp"]
        if previous is not None and stamp - previous > MAX_GAP_NS:
            count = 0
        count = count + 1 if row[key] else 0
        previous = stamp
        goal = gate.next_goal(stamp, row["intent"], (0.0, 0.0, row["z_mm"]), row["width"],
                              vision=dict(stamp=stamp, aligned=row[key]))
        assert (goal == 35.0) == (row["intent"] and count >= 3)
        if goal == 35.0:
            return row["frame"]
    return None


def wrist_evidence(source, feature, post_pause):
    if source == "direct":
        return True, None
    if source != "supplement" or feature["pixels"] is None:
        return False, None
    _, top, width, _, left, right = feature["pixels"]
    edge = None if left is None or right is None else (top - (left[1] + right[1]) / 2) / width
    return post_pause or (edge is not None and edge <= SUPPLEMENT_EDGE_MAX), edge


def one_episode(placement, frames, projected, reference, models, truth):
    height = RelativeHeight(*models)
    image = {r["frame"]: r for r in projected}
    truth = {r["frame"]: r for r in truth}
    seq, states = [], Counter()
    for old in frames:
        i = old["frame"]
        feature = image.get(i)
        if feature is not None:
            assert feature["stamp"] == old["stamp"] and abs(feature["xyz"][2] - old["z_mm"]) < 1e-5
        value, alternate, settled, height_evidence = height.update(old["stamp"], feature)
        source = feature["source"] if feature else None
        wrist_valid, edge = wrist_evidence(source, feature, old["qualified_after_pause"])
        accepted = bool(old["new_over"] and wrist_valid and height_evidence is not None)
        seq.append(dict(old, shared=accepted, source=source, estimated_height_mm=value,
                        wrist_height_mm=alternate, height_qualification=height_evidence, settled=settled,
                        wrist_qualified=wrist_valid, edge=edge))
        if source:
            states[source + ("_ready" if accepted else "_blocked")] += 1
    previous = first_close(placement, seq, "candidate_aligned")
    assert previous == reference["resume_frame"]
    current = first_close(placement, seq, "shared")
    t = reference["expert_frame"]
    relevant = {t, *(i for tick in (previous, current, t) if tick is not None for i in range(tick - 2, tick + 1))}

    def field(row):
        i = row["frame"]
        return dict(frame=i, offset=i-t, source=row["source"], old_allows=row["candidate_aligned"],
                    relative_height_mm=row["estimated_height_mm"], shared_allows=row["shared"],
                    wrist_height_mm=row["wrist_height_mm"], height_qualification=row["height_qualification"],
                    expert_relative_mm=truth[i]["expert_relative_mm"], overhead=row["new_over"],
                    wrist_qualified=row["wrist_qualified"], edge=row["edge"])

    frames = [field(row) for row in seq if row["frame"] in relevant]
    return dict(expert=t, prior_frame=previous, frame=current, old=label(previous, t), new=label(current, t),
                states=states, selected_frames=frames), seq


def replay(root, measurements):
    paths = dict(placement=root / "gate1127/candidate/b1_placement.py",
                 base=root / "b1_wrist_resume_descent/frames_private.json",
                 previous=root / "b1_wrist_resume_descent/outcomes.json",
                 source=root / "b1_wrist_short_memory/frame_private.json",
                 geometry=root / "b1_wrist_relative_height/surface_frames_private.json",
                 live=root / "b1_exec_chain_field_v2_private.json")
    previous = read(paths["previous"])
    identities = read(paths["live"])["live_hashes"]
    data = read(measurements)
    assert all(identities[name] == data["identity"][name]
               for name in ("runner.py", "b1_placement.py", "b1_alignment_gate.py"))
    assert sha(paths["placement"]) == identities["b1_placement.py"] == previous["guard_hashes"]["b1_placement.py"]
    # Existing private files can be formatted differently on the two hosts.
    raw, truth, old = (read(paths[k]) for k in ("base", "geometry", "source"))
    spec = importlib.util.spec_from_file_location("frozen_placement", paths["placement"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    results, trace = {}, {}
    for group, cases in raw.items():
        extracted = data["replay"][group]
        assert cases.keys() == extracted.keys() and not cases.keys() & data["calibration"][group].keys()
        model, wrist_model, receipt = calibrate(data["calibration"][group])
        outcomes = {}
        trace[group] = {}
        for episode, seq in cases.items():
            keys = ("stamp", "intent", "wrist", "supplement", "new_over")
            assert [[r[k] for k in keys] for r in seq] == [[r[k] for k in keys] for r in old[group][episode]]
            outcome, extended = one_episode(module.B1Placement, seq, extracted[episode],
                                            previous["cases"][group][episode], (model, wrist_model), truth[group][episode])
            outcomes[episode] = outcome
            trace[group][episode] = extended
        totals = {k: Counter(r[k] for r in outcomes.values()) for k in ("old", "new")}
        results[group] = dict(calibration=receipt, summary=totals,
                              on_time_retained=sum(r["old"] == r["new"] == "on_time" for r in outcomes.values()),
                              originally_on_time={ep: r["new"] for ep, r in outcomes.items() if r["old"] == "on_time"},
                              cases=outcomes)
    assert {g: len(v["cases"]) for g, v in results.items()} == {"archive": 20, "regression": 32}
    evidence = dict(settings=dict(lower_mm=LOWER_MM, moving_upper_mm=MOVING_UPPER_MM,
                                  settled_upper_mm=SETTLED_UPPER_MM, settled_span_mm=SETTLED_SPAN_MM,
                                  max_estimator_disagreement_mm=MAX_ESTIMATOR_DISAGREEMENT_MM,
                                  settled_penalty=SETTLED_PENALTY, supplement_edge_max=SUPPLEMENT_EDGE_MAX,
                                  reference_frames=WINDOW, confirmation_frames=3),
                    inputs={**{k: sha(v) for k, v in paths.items()}, "measurements": sha(measurements)},
                    source_hashes=data["identity"], results=results)
    return evidence, trace


if __name__ == "__main__":
    result, frames = replay(Path(sys.argv[1]), Path(sys.argv[2]))
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_bytes((json.dumps(frames, allow_nan=False, separators=(",", ":")) + "\n").encode())
    print(json.dumps(result, allow_nan=False, indent=2))
