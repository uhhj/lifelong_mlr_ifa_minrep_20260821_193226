"""Independently verify event timing and geometry on the archived replay."""

from collections import Counter
from pathlib import Path
import json
import sys

from replay import MAX_GAP_NS, TARGET, read, replay


def timing(rows, key):
    # An invalid sample or gap breaks the required streak.
    for a, b, c in zip(rows, rows[1:], rows[2:]):
        if (all(r[key] for r in (a, b, c)) and c["intent"]
                and 0 < b["stamp"] - a["stamp"] <= MAX_GAP_NS
                and 0 < c["stamp"] - b["stamp"] <= MAX_GAP_NS):
            return c["frame"]
    return None


def check(root, data, expected):
    result, trace = replay(root, data)
    assert result == expected
    raw = read(root / "b1_gate_frame_review/frame_close_private.json")
    height_usage, geometry, residual = {}, Counter(), {}
    for group, episodes in trace.items():
        usage = height_usage[group] = Counter()
        cases = result["results"][group]["cases"]
        residual[group] = {}
        for ep, rows in episodes.items():
            case = cases[ep]
            assert timing(rows, "shared") == case["frame"]
            assert timing(rows, "candidate_aligned") == case["prior_frame"]
            assert all(not r["shared"] or (r["height_qualification"] and r["wrist_qualified"] and r["new_over"])
                       for r in rows)
            for r in rows:
                if r["wrist_qualified"] and r["new_over"]:
                    usage[(r["source"]) + ("_allowed" if r["shared"] else "_height_blocked")] += 1
            if case["frame"] is not None and case["new"] == "early":
                first = next(r for r in case["selected_frames"] if r["frame"] == case["frame"])
                residual[group][ep] = dict(offset=first["offset"], above_grasp_mm=first["expert_relative_mm"])
                if ep in raw:
                    r = next(r for r in raw[ep] if r["frame"] == case["frame"])
                    residual[group][ep]["xy_from_grasp_mm"] = r["expert_gap_mm"]
            if ep not in raw:
                continue
            lookup = {r["frame"]: r for r in raw[ep]}
            for triple in zip(rows, rows[1:], rows[2:]):
                refs = [lookup.get(r["frame"]) for r in triple]
                if not (all(r is not None and r["frame"] < r["contact"] and r["opening_mm"] > 49 for r in refs)
                        and triple[-1]["intent"]
                        and all(0 < b["stamp"] - a["stamp"] <= MAX_GAP_NS and b["frame"] == a["frame"] + 1
                                for a, b in zip(triple, triple[1:]))):
                    continue
                if all(r["z_contact_delta_mm"] > 12 and r["expert_gap_mm"] <= 8 for r in refs):
                    tag = "too_high"
                elif all(abs(r["z_contact_delta_mm"]) <= 8 and r["expert_gap_mm"] >= 20 for r in refs):
                    tag = "lateral_miss"
                elif all(abs(r["z_contact_delta_mm"]) <= 8 and r["expert_gap_mm"] <= 8 for r in refs):
                    tag = "near_contact"
                else:
                    continue
                geometry[tag] += 1
                geometry[tag + "_old"] += int(timing(triple, "candidate_aligned") is not None)
                geometry[tag + "_new"] += int(timing(triple, "shared") is not None)
        assert usage["direct_height_blocked"] and usage["supplement_height_blocked"]

    focus = trace["archive"][TARGET]
    by_frame = {r["frame"]: r for r in focus}
    assert not any(by_frame[j]["shared"] for j in range(100, 103))
    arrival = [by_frame[j] for j in range(112, 115)]
    assert timing(arrival, "shared") == 114
    old_pause = trace["archive"]["20261120_155916_4148710"]
    assert timing(old_pause, "shared") == 148
    assert not any(r["shared"] for r in old_pause if 101 <= r["frame"] <= 103)
    return dict(episodes=52, height_usage=height_usage, archive_geometry=geometry,
                residual_early=residual, target_old_window_all_blocked=True,
                target_confirmed_after_arrival_frame=114, prior_pause_first_frame=148)


if __name__ == "__main__":
    evidence = check(Path(sys.argv[1]), Path(sys.argv[2]), read(Path(sys.argv[3])))
    print(json.dumps(evidence, indent=2, allow_nan=False))
