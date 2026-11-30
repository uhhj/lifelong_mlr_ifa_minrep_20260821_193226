"""Compare installed B1 and the height-aware offline candidate on archived evidence only."""

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "piper_b1_wrist_resume_descent_20261129"))
from descent_after_pause import DescentAfterPause


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def prepare(source, band, settings, threshold):
    tracker = DescentAfterPause(settings)
    prepared = []
    for raw in source:
        altitude_ok = band[0] <= raw["z_mm"] <= band[1]
        edge = raw["optical"]
        direct_or_edge = raw["wrist"] or (raw["supplement"] and edge is not None
                                          and edge["normalized_offset"] <= threshold)
        motion = tracker.step(raw, altitude_ok)
        post_pause = raw["supplement"] and motion is not None and motion["allow"]
        candidate = bool(raw["new_over"] and altitude_ok and (direct_or_edge or post_pause))
        assert candidate == raw["candidate_aligned"]
        assert altitude_ok == raw["height_ok"]
        prepared.append(dict(raw, installed=bool(raw["old_over"] and raw["wrist"]),
                             candidate=candidate, candidate_wrist_ok=bool(direct_or_edge or post_pause)))
    return prepared


def run_gate(placement, seq, version, *, challenge=None, band=None):
    gate = placement()
    count = 0
    last = None
    for index, row in enumerate(seq):
        t, z = row["stamp"], row["z_mm"]
        marker, aligned = t, row[version]
        if challenge is not None:
            if index >= 1 and challenge == "long_sample_gap":
                t += 51_000_000
            marker = t
            if index == 1 and challenge == "stale_alignment":
                marker -= 1
            if challenge == "detected_lateral_miss":
                aligned = False
            if challenge == "above_height_band":
                z = max(z, band[1] + 12.0)
                if version == "candidate":
                    aligned = bool(row["new_over"] and row["candidate_wrist_ok"] and band[0] <= z <= band[1])
        if last is not None and t - last > 50_000_000:
            count = 0
        count = count + 1 if aligned and marker == t else 0
        last = t
        intent = True if challenge is not None else row["intent"]
        goal = gate.next_goal(t, intent, (0.0, 0.0, z), row["width"],
                              vision={"stamp": marker, "aligned": aligned})
        assert goal == (35.0 if count >= 3 and intent else None)
        if goal is not None:
            assert gate.phase == "closing" and gate.close_z == z
            return row["frame"]
    return None


def timing(frame, reference):
    if frame is None:
        return "absent"
    offset = frame - reference
    return "early" if offset < -8 else "late" if offset > 8 else "within8"


def classify_geometry(row):
    if row is None or row["frame"] >= row["contact"] or row["opening_mm"] <= 49:
        return "other"
    xy, z = row["expert_gap_mm"], row["z_contact_delta_mm"]
    if xy <= 8 and abs(z) <= 8:
        return "near_contact"
    if xy >= 20 and abs(z) <= 8:
        return "lateral_miss"
    if xy <= 8 and z > 12:
        return "too_high"
    if xy >= 20 and z > 12:
        return "lateral_and_high"
    return "other"


def triples(seq):
    for i in range(2, len(seq)):
        group = seq[i - 2:i + 1]
        if all(0 < b["stamp"] - a["stamp"] <= 50_000_000 and b["frame"] == a["frame"] + 1
               for a, b in zip(group, group[1:])):
            yield group


def current_phase_counts(placement, seq, geometry):
    names = ("near_contact", "lateral_miss", "too_high", "lateral_and_high")
    result = {name: dict(windows=0, installed_triggers=0, candidate_triggers=0) for name in names}
    for group in triples(seq):
        reference = [geometry.get(row["frame"]) for row in group]
        phase = classify_geometry(reference[-1])
        if not group[-1]["intent"] or phase not in result:
            continue
        if any(classify_geometry(ref) != phase for ref in reference):
            continue
        for row, ref in zip(group, reference):
            assert row["stamp"] == ref["stamp"] and abs(row["width"] - ref["opening_mm"]) < 1e-4
        result[phase]["windows"] += 1
        for version in ("installed", "candidate"):
            result[phase][version + "_triggers"] += run_gate(placement, group, version) is not None
    return result


def challenging_windows(placement, seq, version, band, selection):
    positive = next((group for group in triples(seq) if all(
        r[version] and r["open"] and selection(r) for r in group)), None)
    if positive is None:
        return {}
    return {challenge: run_gate(placement, positive, version, challenge=challenge, band=band) is not None
            for challenge in ("ready", "detected_lateral_miss", "above_height_band", "long_sample_gap",
                              "stale_alignment")}


def replay(root, field):
    inputs = dict(frames=root / "b1_wrist_resume_descent/frames_private.json",
                  previous=root / "b1_wrist_resume_descent/outcomes.json",
                  calibration=root / "b1_close_height/calibration.json",
                  geometry=root / "b1_gate_frame_review/frame_close_private.json",
                  placement=root / "gate1127/candidate/b1_placement.py",
                  alignment=root / "gate1127/wrist_update/b1_alignment_gate.py",
                  wrist_prediction=root / "gate1127/round_1128/station/ode_wrist_alignment.py")
    hashes = {name: sha(path) for name, path in inputs.items()}
    assert hashes["placement"] == field["live_hashes"]["b1_placement.py"]
    assert hashes["alignment"] == field["live_hashes"]["b1_alignment_gate.py"]
    assert hashes["wrist_prediction"] == field["live_hashes"]["ode_wrist_alignment.py"]
    assert "aligned=distance<=OVERHEAD_TOLERANCE_MM and wrist_centered" in inputs["wrist_prediction"].read_text(encoding="utf8")
    placement = module(inputs["placement"]).B1Placement
    prior = read(inputs["previous"])
    assert hashes["placement"] == prior["guard_hashes"]["b1_placement.py"]
    assert hashes["calibration"] == prior["height_sha"]
    bands = read(inputs["calibration"])["fit_counts"]
    geometry = read(inputs["geometry"])
    groups = {}
    for name, episodes in read(inputs["frames"]).items():
        stats = {v: Counter() for v in ("installed", "candidate")}
        challenges = {v: Counter() for v in stats}
        totals = {}
        details = {}
        early_geometry = []
        band = [bands[name][k] for k in ("min_mm", "max_mm")]
        for episode, source in episodes.items():
            reference = prior["cases"][name][episode]
            seq = prepare(source, band, prior["settings"], prior["legacy_optical_threshold"])
            known = {row["frame"]: row for row in geometry.get(episode, [])}
            details[episode] = {}
            for version in stats:
                first = run_gate(placement, seq, version)
                first_class = timing(first, reference["expert_frame"])
                stats[version][first_class] += 1
                if version == "candidate":
                    assert first == reference["resume_frame"]
                details[episode][version] = dict(first_frame=first, timing=first_class,
                                                first_geometry=classify_geometry(known.get(first)) if known else None)
                if version == "candidate" and first_class == "early" and first in known:
                    evidence = known[first]
                    measured = next(r for r in seq if r["frame"] == first)
                    early_geometry.append(dict(episode=episode, frame=first, frames_vs_expert=first-reference["expert_frame"],
                                               xy_from_grasp_mm=evidence["expert_gap_mm"],
                                               z_above_grasp_mm=evidence["z_contact_delta_mm"],
                                               absolute_z_mm=measured["z_mm"],
                                               direct_wrist=measured["wrist"], fallback=measured["supplement"]))
                def near(row):
                    return (abs(row["frame"] - reference["expert_frame"]) <= 8 and row["near"] and
                            (not known or classify_geometry(known.get(row["frame"])) == "near_contact"))

                results = challenging_windows(placement, seq, version, band, near)
                if results:
                    challenges[version]["episodes"] += 1
                    challenges[version].update({key: int(ok) for key, ok in results.items()})
            if known:
                for phase, counts in current_phase_counts(placement, seq, known).items():
                    totals.setdefault(phase, Counter()).update(counts)
        groups[name] = dict(episodes=len(episodes), first=stats, controlled=challenges,
                            natural_sliding_three_frame_windows=totals, early_geometry=early_geometry,
                            per_episode=details)
    assert {name: group["episodes"] for name, group in groups.items()} == {"archive": 20, "regression": 32}
    assert all(sum(group["controlled"]["candidate"].values()) > 0 for group in groups.values())
    return dict(input_hashes=hashes, groups=groups)


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1]), read(Path(sys.argv[2]))), indent=2, allow_nan=False))
