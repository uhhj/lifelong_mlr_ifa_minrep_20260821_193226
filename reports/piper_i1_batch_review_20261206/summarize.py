"""Build lightweight evidence from this batch's two read-only audit streams."""

from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys


# Paired frames reviewed at grasp, release, and after withdrawal. Frame rows are zero-based.
TAIL_CUTS = {
    "221434": (239, "static_gap_after_release"),
    "221533": (239, "hand_entering_after_release"),
    "222845": (178, "hand_entering_after_release"),
    "223021": (210, "hand_entering_after_release"),
    "223332": (171, "post_task_arm_motion_and_gripper_closure"),
}
WRONG_LABEL = {"221039", "221110"}
FAIL_END = {"221022": "unmoved", "221959": "manual_reset", "222110": "outside_dishes",
            "222218": "outside_dishes", "222359": "outside_dishes", "222752": "outside_dishes"}


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def verify_and_summarize(inventory, observations, contexts, confirmation):
    stored = inventory["episodes"]
    names = [e["episode"] for e in stored]
    assert names == confirmation["finalized"] and not confirmation["unfinished"]
    assert len(names) == len(set(names)) == len(observations) == len(contexts)
    assert names[-1] == confirmation["most_recent_any_batch"]
    episodes = []
    for item in stored:
        name = item["episode"]
        time = name[9:15]
        r, ctx = observations[name], contexts[name]
        n, a, f = r["pairs"], r["target"], r["feedback"]
        assert "error" not in ctx and item["pairs"] == n
        assert (r["task"], r["outcome"]) == (item["task"], item["outcome"])
        assert r["source"] == "direct_can_rx" and [n, a["valid"], f["valid"]] == r["summary_counts"]
        assert not r["nonincreasing_pairs"] and n == f["valid"] and n == a["valid"] + a["leading"]
        for stream in r["streams"].values():
            assert stream["max_filename_error_ns"] <= 500
            assert not any(stream.get(key, 0) for key in ("bad", "unmatched_rows", "different_from_overhead",
                                                          "repeated_pixels", "backwards_or_duplicate"))
        can, bus = r.get("independent_can", {}), r["passive_can"]
        assert bus["status_frames"] and not bus["errors"] and not bus["status_faults"]
        flags = sum(axis["flags"] for axis in bus["hold"] if axis is not None)
        peak = max((axis["max_deg"] for axis in bus["hold"] if axis and axis["max_deg"] is not None), default=None)
        if a["valid"]:
            assert can["anchors"] and can["target_exact"] == a["valid"] and can["feedback_exact"] == n
            assert r["alignment_sha256"] == can["alignment_sha256"]
            assert min(a["age_ms"][0], f["age_ms"][0]) >= 0
            assert a["leading"] == ctx["first_valid_row"]
        outcome = item["outcome"]
        cut = TAIL_CUTS.get(time)
        gaps = ctx.get("camera_gaps_over_80ms", [])
        visual_result = "pink_dish" if outcome == "success" else FAIL_END[time]
        if outcome != "success":
            decision = "exclude_" + outcome
        elif time in WRONG_LABEL:
            assert r["task"] == "B1"
            decision = "exclude_wrong_task_label"
        else:
            assert r["task"] == "I1"
            assert all(event and event["target_present"] for event in r["grip_events"].values())
            assert a["valid"] and any(axis and axis["tested"] for axis in bus["hold"])
            if flags:
                assert ctx["held_events"]
                decision = "review_held_axis_step"
            elif gaps and not cut:
                decision = "review_camera_gap_in_motion"
            else:
                decision = "candidate"
        entry = dict(episode=name, task=r["task"], field_outcome=outcome, visual_result=visual_result,
                     decision=decision, pairs=n, valid_actions=a["valid"], valid_feedback=f["valid"],
                     leading_null_actions=a["leading"], leading_seconds=ctx.get("first_valid_s"),
                     pre_action_max_joint_motion_deg=max(ctx["pre_command_feedback_range_deg_and_mm"][:6])
                     if a["valid"] else None, camera_skew_max_ms=r["camera_skew_ms"][-1],
                     camera_skips={k: r["streams"][k]["skipped"] for k in ("overhead", "wrist")},
                     pair_gap_max_ms=r["pair_gap_ms"][-1], rate_hz=r["pair_rate_hz"],
                     target_age_ms=a.get("age_ms"), feedback_age_ms=f.get("age_ms"),
                     final_target_gripper_mm=a["first_min_final_gripper_mm"][-1] if a["valid"] else None,
                     final_feedback_gripper_mm=f["first_min_final_gripper_mm"][-1],
                     grip_release_row=(r["grip_events"]["release"] or {}).get("row"),
                     joint_tracking_p95_deg=r.get("joint_tracking_p95_deg"),
                     target_can_exact=can.get("target_exact"), feedback_can_exact=can.get("feedback_exact"),
                     can_errors=bus["errors"], arm_fault_status_frames=bus["status_faults"],
                     hold_peak_deg=peak, hold_flags=flags, alignment_sha256=r["alignment_sha256"])
        if gaps:
            entry["camera_gap_context"] = gaps
        if flags:
            entry["held_events"] = ctx["held_events"]
        if decision == "candidate":
            last = cut[0] if cut else n - 1
            assert a["leading"] <= entry["grip_release_row"] < last < n
            entry["training_rows_inclusive"] = [a["leading"], last]
            if cut:
                entry["tail_trim"] = cut[1]
        episodes.append(entry)

    candidates = [e for e in episodes if e["decision"] == "candidate"]
    return dict(batch=inventory["batch"], first_started=names[0], last_saved=stored[-1]["saved"],
                initial_inventory_at=inventory["observed"], confirmed_at=confirmation["observed"],
                total=len(episodes), task_counts=dict(Counter(e["task"] for e in episodes)),
                field_counts=dict(Counter(e["field_outcome"] for e in episodes)),
                decisions=dict(Counter(e["decision"] for e in episodes)),
                paired_frames=sum(e["pairs"] for e in episodes),
                valid_actions=sum(e["valid_actions"] for e in episodes),
                independent_can_feedback_matches=sum(e["feedback_can_exact"] or 0 for e in episodes),
                candidate_training_rows=sum(e["training_rows_inclusive"][1]-e["training_rows_inclusive"][0]+1
                                            for e in candidates),
                candidate_episodes_with_leading_trim=sum(e["leading_null_actions"] > 0 for e in candidates),
                candidate_tail_trim_count=sum("tail_trim" in e for e in candidates),
                camera_skew_max_ms=max(e["camera_skew_max_ms"] for e in episodes),
                typical_target_age_ms=median(e["target_age_ms"][1] for e in candidates), episodes=episodes)


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    inventory, *observations = read(directory / "observations.ndjson")
    *context, confirmation = read(directory / "motion_context.ndjson")
    evidence = verify_and_summarize(inventory, {r["episode"]: r for r in observations},
                                   {r["episode"]: r for r in context}, confirmation)
    print(json.dumps(evidence, ensure_ascii=True, allow_nan=False, indent=2))
