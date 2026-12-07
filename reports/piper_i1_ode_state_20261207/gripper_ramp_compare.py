"""Compare continuous I1 jaw predictions with two causal binary, rate-limited adapters."""

import argparse
from collections import Counter
from itertools import product
import json
from math import floor
from pathlib import Path
import sys

import numpy as np


PHASES = ("close", "release")
CLOSE, OPEN, CONFIRM = 35.0, 55.0, 3


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def expert_onset(width, valid, gap, crossing, direction):
    """Label the start of a sustained departure into an identified expert transition."""
    if crossing is None:
        return None
    end = crossing + CONFIRM
    for i in range(max(3, crossing-24), crossing+1):
        if not valid[i-3:end].all() or gap[i-3:end-1].any():
            continue
        previous = width[i-3:i]
        if np.ptp(previous) > 2.0:
            continue
        displacement = direction*(width[i:end]-np.median(previous))
        if displacement[0] >= 0.8 and np.min(displacement[:3]) >= 0.8 and displacement[2] >= 2.5:
            if np.min(displacement) >= 0.5:
                return i
    return None


def onset_refs(width, valid, gap, crossings):
    return {p: expert_onset(width, valid, gap, crossings[p], sign)
            for p, sign in zip(PHASES, (-1, 1))}


def calibrate_endpoints(ev, caches, train):
    """Give each clean expert episode one vote per plateau and per motion direction."""
    platforms = {"closed": [], "open": []}
    speed = {"close": [], "release": []}
    for ep in train:
        sl = slice(ep["start"], ep["stop"])
        width, valid, gap, stamp = [caches[x][sl] for x in ("command_mm", "valid", "gap", "stamp")]
        events = ev.grip_events(width, valid, gap)
        closing, release = [events[k] for k in PHASES]
        if closing is None or release is None:
            continue
        row = np.arange(len(width))
        closed = valid & (width <= CLOSE) & (row >= closing) & (row < release)
        opened = valid & (width >= OPEN) & ((row < closing) | (row >= release))
        for label, plateau in (("closed", closed), ("open", opened)):
            if plateau.sum() >= CONFIRM:
                platforms[label].append(float(np.median(width[plateau])))
        onsets = onset_refs(width, valid, gap, events)
        for p, direction in zip(PHASES, (-1, 1)):
            start, end = onsets[p], events[p]+CONFIRM
            if start is None:
                continue
            slots = np.arange(start, min(end, len(width)))
            dt = np.diff(stamp)[slots-1]/1e9
            diff = direction*(width[slots] - width[slots-1])
            middle = (width[slots] + width[slots-1])/2
            keep = (valid[slots] & valid[slots-1] & ~gap[slots-1] & (dt > 0) & (dt <= .05)
                    & (diff >= .5) & (middle >= CLOSE-10) & (middle <= OPEN+10))
            if keep.sum() >= 2:
                speed[p].append(float(np.median(diff[keep]/dt[keep])))
    require(all(len(v) >= 10 for v in [*platforms.values(), *speed.values()]),
            "Too few clean expert platforms or transition speeds for a robust rate limit")
    params = {f"{k}_mm": float(np.median(v)) for k, v in platforms.items()}
    params.update({f"{k}_mm_s": float(np.median(v)) for k, v in speed.items()})
    require(params["closed_mm"] < CLOSE < OPEN < params["open_mm"], "Teacher plateaus do not span both score thresholds")
    params["episode_counts"] = {"plateaus": {k: len(v) for k, v in platforms.items()},
                              "speeds": {k: len(v) for k, v in speed.items()}}
    params["speed_definition"] = "median of per-episode median directed finite differences in main 25–65 mm transition, real timestamps"
    return params


def replay(ev, model_api, model, cached, episodes, batch):
    plans = [(ep, ev.replay_starts(cached["gap"][ep["start"]:ep["stop"]])) for ep in episodes]
    starts = [ep["start"]+t for ep, rows in plans for t in rows]
    predictions = ev.infer(model_api.predict_raw, model, cached["images"], cached["state"], cached["command"],
                           starts, starts, batch)
    cases = []
    cursor = 0
    for ep, rows in plans:
        sl = slice(ep["start"], ep["stop"])
        raw = np.full(ep["stop"]-ep["start"], np.nan)
        for t in rows:
            raw[t:t+ev.HORIZON] = predictions[cursor, :, 6]
            cursor += 1
        command, valid, gap = [cached[key][sl] for key in ("command_mm", "valid", "gap")]
        references = ev.grip_events(command, valid, gap)
        cases.append(dict(episode=ep, raw=raw, command=command, valid=valid, gap=gap,
                          stamp=cached["stamp"][sl], feedback=cached["state"][sl, 6], references=references,
                          expert_onsets=onset_refs(command, valid, gap, references)))
    require(cursor == len(predictions), "Replay predictions did not map to exact archive chunks")
    return cases


def ramp(ev, case, fit, advance=None):
    raw, gap, stamp = [case[k] for k in ("raw", "gap", "stamp")]
    out = np.full_like(raw, np.nan)
    switches = []
    segments = ev.runs(np.isfinite(raw), gap, minimum=1)
    close_threshold, open_threshold = (CLOSE, OPEN) if advance is None else (CLOSE+advance[0], OPEN-advance[1])
    for lo, hi in segments:
        value = float(case["feedback"][lo])
        is_open = value >= (CLOSE+OPEN)/2
        armed = True
        for i in range(lo, hi):
            goal = raw[i]
            if advance is None:
                requested = False if goal <= CLOSE else True if goal >= OPEN else is_open
            else:
                requested = is_open
                if armed and i > lo:
                    previous = raw[i-1]
                    trend = goal - raw[max(lo, i-2)]
                    if is_open and previous > close_threshold >= goal and trend <= -.6:
                        requested = False
                    if not is_open and previous < open_threshold <= goal and trend >= .6:
                        requested = True
            if requested != is_open:
                is_open = requested
                switches.append(("release" if is_open else "close", i))
                armed = False
            dt = float(stamp[i]-stamp[i-1])/1e9 if i > lo else 0.0
            limit = fit["release_mm_s"] if is_open else fit["close_mm_s"]
            endpoint = fit["open_mm"] if is_open else fit["closed_mm"]
            value += float(np.clip(endpoint-value, -limit*dt, limit*dt))
            out[i] = value
            # Both the model and the simulated command must finish this side of the stroke
            # before an overlapping early threshold can trigger the other direction.
            if (is_open and min(goal, value) >= OPEN) or (not is_open and max(goal, value) <= CLOSE):
                armed = True
    return out, switches, segments


def threshold_reversals(ev, width, valid, gap):
    """Count confirmed open↔closed switches within each continuous scored span."""
    movements = Counter()
    for lo, hi in ev.runs(np.isfinite(width) & valid, gap, minimum=CONFIRM):
        part = width[lo:hi]
        edges = gap[lo:hi]
        events = [(start, "close") for start, _ in ev.runs(part <= CLOSE, edges)]
        events += [(start, "release") for start, _ in ev.runs(part >= OPEN, edges)]
        prior = None
        for _, state in sorted(events):
            if prior is not None and prior != state:
                movements[state] += 1
            prior = state
    return sum(max(0, movements[p]-1) for p in PHASES)


def summarize_events(rows):
    result = {}
    for phase in PHASES:
        events = [e["phases"][phase] for e in rows]
        timed = [e for e in events if e["status"] == "timed"]
        missed = sum(e["status"] == "missed" for e in events)
        result[phase] = dict(scored=len(timed)+missed, timed=len(timed), missed=missed,
                             uncovered=sum(e["status"] == "expert_event_outside_covered_clean_rows" for e in events),
                             no_reference=sum(e["status"] == "no_clean_expert_event" for e in events),
                             within_8_frames=sum(abs(e["offset_frames"]) <= 8 for e in timed),
                             early_gt_8=sum(e["offset_frames"] < -8 for e in timed),
                             late_gt_8=sum(e["offset_frames"] > 8 for e in timed),
                             signed_median_ms=round(float(np.median([e["offset_ms"] for e in timed])), 3) if timed else None,
                             abs_median_ms=round(float(np.median([abs(e["offset_ms"]) for e in timed])), 3) if timed else None)
    return result


def intent_compare(case, predicted):
    rows = {}
    for phase in PHASES:
        ref = case["expert_onsets"][phase]
        got = predicted[phase]
        if ref is None:
            status = "no_clean_expert_event"
        elif not (case["valid"][ref] and np.isfinite(case["raw"][ref])):
            status = "expert_event_outside_covered_clean_rows"
        elif got is None:
            status = "missed"
        else:
            status = "timed"
        entry = dict(status=status, expert_row=ref, predicted_row=got)
        if status == "timed":
            entry.update(offset_frames=got-ref, offset_ms=round(float((case["stamp"][got]-case["stamp"][ref])/1e6), 3))
        rows[phase] = entry
    return dict(episode=case["episode"]["episode_id"], phases=rows)


def score(ev, cases, fit, scheme, advance=None):
    command_rows, intent_rows, extras = [], [], []
    for case in cases:
        if scheme == "continuous":
            width = case["raw"]
            scored = case["valid"] & np.isfinite(width)
            detected = ev.grip_events(width, scored, case["gap"])
            intents = onset_refs(width, scored, case["gap"], detected)
            intent_extra = None
            segments = ev.runs(np.isfinite(width), case["gap"], minimum=1)
        else:
            width, switches, segments = ramp(ev, case, fit, advance if scheme == "early_ramp" else None)
            close = next((i for p, i in switches if p == "close"), None)
            opened = next((i for p, i in switches if p == "release" and close is not None and i > close), None)
            intents = dict(close=close, release=opened)
            by_phase = Counter(p for p, _ in switches)
            intent_extra = sum(max(0, by_phase[p]-1) for p in PHASES)
        row = ev.compare_grip(case["episode"], width, case["command"], case["valid"],
                              case["stamp"], case["gap"], case["references"])
        command_rows.append(row)
        intent_rows.append(intent_compare(case, intents))
        extra = threshold_reversals(ev, width, case["valid"], case["gap"])
        startup_at = {lo for lo, _ in segments}
        startup_events = [p for p, e in row["phases"].items() if e["status"] == "timed" and e["predicted_row"] in startup_at]
        extras.append(dict(episode=row["episode"], command_extra_reversals=extra, intent_extra_reversals=intent_extra,
                           reinitializations=max(0, len(segments)-1), command_events_at_segment_start=startup_events))
    return dict(command=summarize_events(command_rows), intent=summarize_events(intent_rows),
                sustained_open_during_expert_carry=sum(r["sustained_open_during_expert_carry"] is True for r in command_rows),
                command_extra_reversals=sum(r["command_extra_reversals"] for r in extras),
                intent_extra_reversals=sum(r["intent_extra_reversals"] for r in extras) if scheme != "continuous" else None,
                command_events_at_segment_start=sum(len(r["command_events_at_segment_start"]) for r in extras),
                official_threshold_summary=ev.summarize_timing(command_rows),
                command_outcomes=command_rows, intent_outcomes=intent_rows, reversals=extras)


def rank_candidate(results):
    """Rank shared validation candidates before reading any test outputs."""
    carries = sum(r["sustained_open_during_expert_carry"] for r in results)
    misses = sum(r["command"][p]["missed"] for r in results for p in PHASES)
    extras = sum(r["command_extra_reversals"] for r in results)
    on_time = sum(r["command"][p]["within_8_frames"] for r in results for p in PHASES)
    timed = [abs(e["offset_ms"]) for r in results for row in r["command_outcomes"]
             for e in row["phases"].values() if e["status"] == "timed"]
    intent = [abs(e["offset_ms"]) for r in results for row in r["intent_outcomes"]
              for e in row["phases"].values() if e["status"] == "timed"]
    return (carries, misses, extras, -on_time, float(np.median(timed)) if timed else 1e9,
            float(np.median(intent)) if intent else 1e9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limited-grid", action="store_true", help="Replay the initial 0–20 mm advance grid.")
    parser.add_argument("--output", type=Path, help="Create a new JSON report. Omit to write JSON to stdout only.")
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("The output file must be a new path")
    require(args.batch > 0, "Positive inference batch required")
    run = args.run.resolve()
    sys.path.insert(0, str(run/"code"))
    import evaluate as ev
    import train as model_api

    metadata = json.loads((run/"cache/metadata.json").read_bytes())
    episodes = {split: [e for e in metadata["episodes"] if e["split"] == split]
                for split in ("train", "val", "test")}
    require([len(v) for v in episodes.values()] == [61, 8, 8], "Unexpected frozen splits")
    inputs = {name: np.load(run/"cache"/f"{file}.npy", mmap_mode="r", allow_pickle=False) for name, file in
              (("images", "images"), ("state", "state"), ("command", "command"), ("valid", "gripper_valid"),
               ("gap", "gap_after"), ("stamp", "stamps_ns"))}
    inputs["command_mm"] = inputs["command"][:, 6]
    native_gaps = ev.load_dataset_gaps(args.dataset, metadata["episodes"])
    for ep in metadata["episodes"]:
        require(np.array_equal(inputs["gap"][ep["start"]:ep["stop"]], native_gaps[ep["episode_id"]]),
                f"Source/cached gap disagreement: {ep['episode_id']}")
    original = json.loads((run/"offline_evaluation.json").read_bytes())
    checkpoints = ev.matched_runs(run, run/"cache", "ema_050.pt")
    require(all(checkpoints[g]["checkpoint_sha256"] == original["groups"][g]["checkpoint_sha256"] for g in ev.GROUPS),
            "Evaluation checkpoint identities differ from the original results")
    fit = calibrate_endpoints(ev, inputs, episodes["train"])
    margin = 0.05*(fit["open_mm"]-fit["closed_mm"])
    close_advance = max(0, floor((fit["open_mm"]-margin-CLOSE)/5)*5)
    release_advance = max(0, floor((OPEN-fit["closed_mm"]-margin)/5)*5)
    if args.limited_grid:
        close_advance = release_advance = 20
    validation = {}
    for name in ev.GROUPS:
        model = model_api.load_model(checkpoints[name]["checkpoint"], metadata, args.device)
        validation[name] = replay(ev, model_api, model, inputs, episodes["val"], args.batch)
        del model
    grid = []
    for advance in product(range(0, close_advance+1, 5), range(0, release_advance+1, 5)):
        outcomes = [score(ev, validation[g], fit, "early_ramp", advance) for g in ev.GROUPS]
        grid.append((rank_candidate(outcomes), advance))
    selected = min(grid, key=lambda item: (item[0], sum(item[1]), item[1]))
    advance = selected[1]
    schemes = ("continuous", "hysteresis_ramp", "early_ramp")
    result = dict(source=dict(dataset_manifest_sha256=metadata["dataset_manifest_sha256"],
                              sampling_manifest_sha256=metadata["sampling_manifest_sha256"],
                              original_offline_evaluation_sha256=ev.sha(run/"offline_evaluation.json")),
                  method=dict(model="same teacher-forced EMA50 predictions for each group and adapter",
                              initialization="real jaw feedback at the first scored row of each continuous replay segment only",
                              intent_reference="expert ramp onset; continuous predictions have inferred onset, binary adapters have actual latch switches",
                              command_reference=f"first sustained {CLOSE}/{OPEN} mm threshold, {CONFIRM} consecutive frames",
                              limits=fit,
                              epoch=50),
                  validation=dict(selected_close_trigger_mm=CLOSE+advance[0], selected_release_trigger_mm=OPEN-advance[1],
                                  maximum_close_advance_mm=close_advance, maximum_release_advance_mm=release_advance,
                                  grid_definition="5 mm increments within the training endpoint margins (5% of travel)"
                                  if not args.limited_grid else "initial grid up to 20 mm per direction",
                                  damping="direction over current/two preceding samples; rearm at original threshold only after predicted and simulated command both reach the band",
                                  rank_columns=["carry_open", "command_missed", "command_extra_reversals", "negative_within8",
                                                "median_abs_command_ms", "median_abs_intent_ms"],
                                  grid=[dict(advance_mm=list(a), rank=list(rank)) for rank, a in grid],
                                  groups={g: {s: score(ev, validation[g], fit, s, advance) for s in schemes} for g in ev.GROUPS}),
                  test={})
    print(f"Validation froze close={CLOSE+advance[0]:g} mm, release={OPEN-advance[1]:g} mm", file=sys.stderr, flush=True)
    for name in ev.GROUPS:
        model = model_api.load_model(checkpoints[name]["checkpoint"], metadata, args.device)
        cases = replay(ev, model_api, model, inputs, episodes["test"], args.batch)
        del model
        adapter = {s: score(ev, cases, fit, s, advance) for s in schemes}
        expected = original["groups"][name]
        require(adapter["continuous"]["official_threshold_summary"] == expected["gripper"] and
                adapter["continuous"]["command_outcomes"] == expected["gripper_outcomes"],
                f"Fresh continuous {name} replay does not reproduce the archived reference")
        result["test"][name] = dict(checkpoint_sha256=checkpoints[name]["checkpoint_sha256"], adapters=adapter)
        print(f"Finished held-out comparison for {name}", file=sys.stderr, flush=True)
    result["original_continuous_test_reproduced"] = True
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as out:
            out.write(data)
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
