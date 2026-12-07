"""Open-loop I1 field replay using original dual RGB pairs, feedback and verified EMA50 models.

Only observations that led to a logged send are compared. Candidate decisions use
the recorded prior applied target at the chosen image, not simulated robot motion.
The clock charges each operation its recorded median busy time. No actuation,
camera reader, SDK, transport or station runner is imported.
"""

import argparse
import json
import os
import sys
from bisect import bisect_right
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import ModuleType

import cv2
import numpy as np
import torch

SESSIONS = ("153320", "154836", "155150", "161104", "184028")
ROLES = ("external", "wrist")


def isolate():
    def hook(event, args):
        if event.startswith("socket.") or event in {
            "subprocess.Popen",
            "os.system",
            "os.exec",
            "os.fork",
        }:
            raise PermissionError("Offline replay: no networking or command execution")
        if event == "open" and not isinstance(args[0], int):
            name = os.fsdecode(args[0])
            if name.startswith(("/dev/video", "/dev/tty", "/dev/serial/", "/dev/bus/usb/")):
                raise PermissionError("Offline replay: device access denied")

    sys.dont_write_bytecode = True
    sys.addaudithook(hook)


def consecutive(items):
    for i in range(1, len(items)):
        yield items[i - 1], items[i]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def stats(ns):
    if not len(ns):
        return None
    values = np.asarray(ns, dtype=float) / 1e6
    return {
        k: round(float(x), 3)
        for k, x in zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100]))
    }


def event_summary(widths, sends, start):
    low = np.asarray(widths) < 50
    crossed = np.flatnonzero(low)
    reopened = np.flatnonzero(~low & (np.arange(len(low)) > crossed[0])) if len(crossed) else []
    return {
        "min_model_mm": round(min(float(w) for w in widths), 3),
        "first_under_50_s": round((sends[crossed[0]] - start) / 1e9, 3) if len(crossed) else None,
        "next_at_least_50_s": round((sends[reopened[0]] - start) / 1e9, 3) if len(reopened) else None,
    }


def open_case(path):
    events = list(map(json.loads, path.read_bytes().splitlines()))
    (start,) = [r["mono_ns"] for r in events if r["event"] == "start"]
    sent = [r for r in events if r.get("mode") == "execute" and r.get("sent")]
    input_path = path.with_suffix("") / "inputs.jsonl"
    archive = list(map(json.loads, input_path.read_bytes().splitlines()))
    by_stamp = {r["stamp"]: r for r in archive}
    matched = [by_stamp[r["stamp"]] for r in sent]
    stamps = [r["stamp"] for r in sent]
    history = matched[0]["history"][:-1]
    assert len(history) == 7 and len(set(history)) == 7
    pairs = [by_stamp[t] for t in history + stamps]
    assert all(x["history"] == [a["stamp"] for a in pairs[i : i + 8]] for i, x in enumerate(matched))
    assert all(x["q"] == y["q"] and x["p"] == y["p"] for x, y in zip(matched, sent))
    assert all(x["plan"]["previous_sent"] is not None for x in matched)
    assert all(x["stamp"] == max(x["cameras"][r]["host_monotonic_ns"] for r in ROLES) for x in pairs)
    assert all(
        0 < b["stamp"] - a["stamp"] <= 50_000_000
        and all(b["cameras"][k]["sequence"] == a["cameras"][k]["sequence"] + 1 for k in ROLES)
        for a, b in consecutive(pairs)
    )
    assert all(x["skew_ns"] <= 20_000_000 for x in pairs)
    pixels = []
    hasher = sha256()
    for row in pairs:
        raw = (input_path.parent / row["images"]["model"]).read_bytes()
        hasher.update(raw)
        bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        assert bgr.shape == (144, 384, 3)
        pixels.append(np.stack(np.split(bgr[:, :, ::-1], 2, axis=1)))
    return (
        events[0],
        start,
        sent,
        pairs,
        np.stack(pixels),
        {
            "execution_log_sha256": digest(path),
            "inputs_sha256": digest(input_path),
            "ordered_png_sha256": hasher.hexdigest(),
            "archived_pairs_including_history": len(pairs),
            "excluded_unsent_execute_queries": sum(x["mode_at_query"] == "execute" for x in archive)
            - len(sent),
        },
    )


def baseline(model, pairs, pixels, sends, start):
    # Rerun each old chunk exactly once, including its original anchor. Check every selected step.
    errors = []
    offsets = []
    ages, chunk_ages, widths = [], [], []
    costs = {True: [], False: []}
    chunk = None
    for i, row in enumerate(pairs[7:]):
        plan = row["plan"]
        offset = plan["offset"]
        offsets.append(offset)
        if offset == 0:
            frames = np.ascontiguousarray(pixels[i : i + 8].transpose(0, 1, 4, 2, 3)[None])
            chunk = model._rollout(
                frames, np.asarray(row["q"], np.float32), np.asarray(plan["anchor"], np.float32)
            )
            source = row["stamp"]
        assert chunk is not None and source == plan["chunk_stamp"]
        errors.append(abs(np.asarray(row["p"]) - chunk[offset]))
        ages.append(sends[i] - row["stamp"])
        chunk_ages.append(sends[i] - source)
        widths.append(row["p"][6])
        # Subtract idle time waiting for a new frame. Startup service is charged separately.
        if i:
            costs[offset == 0].append(sends[i] - max(sends[i - 1], row["stamp"]))
    err = np.stack(errors)
    assert np.isfinite(err).all()
    return (
        {
            "steps": len(sends),
            "rollouts": offsets.count(0),
            "early_restarts": sum(b == 0 and a < 7 for a, b in consecutive(offsets)),
            "frame_age_ms": stats(ages),
            "chunk_age_ms": stats(chunk_ages),
            "max_ema_joint_rad_error": float(err[:, :6].max()),
            "max_ema_width_mm_error": float(err[:, 6].max()),
            **event_summary(widths, sends, start),
        },
        {k: int(median(v)) if v else ages[0] for k, v in costs.items()},
        ages[0],
    )


def simulate(model, select, pairs, pixels, start, costs, first_cost):
    model.reset_history()
    stamps = [x["stamp"] for x in pairs]
    current = stamps[7]
    prev_seq = (0, 0)
    previous_stamp = None
    sends, ages, chunk_ages, widths, offsets, roll_ms, reuse_ms = [], [], [], [], [], [], []
    previous_index = 6
    jump_count = 0
    max_jump = 0
    early_restarts = 0
    while previous_index < len(pairs) - 1:
        current = max(current, stamps[previous_index + 1])
        index = bisect_right(stamps, current) - 1
        groups = [[x["cameras"][k] for x in pairs[max(0, index - 31) : index + 1]] for k in ROLES]
        window = select(groups, prev_seq)
        selected = [max(f["host_monotonic_ns"] for f in pair) for pair in window]
        sequences = [tuple(f["sequence"] for f in pair) for pair in window]
        expected = stamps[index - 7 : index + 1]
        assert selected == expected and sequences == [
            tuple(row["cameras"][role]["sequence"] for role in ROLES)
            for row in pairs[index - 7 : index + 1]
        ]
        row = pairs[index]
        query = {
            "mode_at_query": "execute",
            "execution": start,
            "q": row["q"],
            "previous_sent": row["plan"]["previous_sent"],
            "previous_stamp": previous_stamp,
            "camera_sequences": sequences[-1],
            "reset_history": False,
        }
        tic = perf_counter_ns()
        prediction = model.predict_window(pixels[index - 7 : index + 1], query, selected, sequences)
        duration = perf_counter_ns() - tic
        assert len(prediction) == 7 and np.isfinite(prediction).all() and model.trace["ready"]
        offset = model.trace["offset"]
        new = offset == 0
        if offsets:
            due = offsets[-1] + index - previous_index
            early_restarts += int(new and due < 8)
            assert offset == (0 if due >= 8 else due)
        if new:
            assert model.trace["chunk_stamp"] == row["stamp"]
            np.testing.assert_allclose(
                model.trace["anchor"], query["previous_sent"], rtol=1e-6, atol=1e-6
            )
        else:
            assert model.trace["chunk_stamp"] == stamps[index - offset]
        (roll_ms if new else reuse_ms).append(duration)
        current += first_cost if not sends else costs[new]
        jump_count += int(index - previous_index > 1)
        max_jump = max(max_jump, index - previous_index)
        sends.append(current)
        ages.append(current - row["stamp"])
        chunk_ages.append(current - model.trace["chunk_stamp"])
        widths.append(prediction[6])
        offsets.append(offset)
        previous_stamp, prev_seq, previous_index = row["stamp"], sequences[-1], index
    return {
        "queries": len(sends),
        "latest_exact_contiguous_windows": len(sends),
        "skipped_query_endpoints": len(pairs) - 7 - len(sends),
        "multi_frame_advances": jump_count,
        "max_sequence_advance": max_jump,
        "rollouts": offsets.count(0),
        "early_restarts": early_restarts,
        "frame_age_ms": stats(ages),
        "chunk_age_ms": stats(chunk_ages),
        "measured_predict_window_new_ms": stats(roll_ms),
        "measured_predict_window_reuse_ms": stats(reuse_ms),
        "past_last_archived_frame_ms": round((current - stamps[-1]) / 1e6, 3),
        **event_summary(widths, sends, start),
    }


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--station", required=True, type=Path)
    args.add_argument("--candidate", required=True, type=Path)
    args.add_argument("--session", choices=SESSIONS, action="append")
    args.add_argument("--device", default="cuda")
    opts = args.parse_args()
    station, candidate = opts.station.resolve(strict=True), opts.candidate.resolve(strict=True)
    isolate()
    sys.path.insert(0, str(candidate))
    catalog = ModuleType("catalog")
    catalog.WORK = station.parent
    sys.modules["catalog"] = catalog
    import i1_policy
    import i1_schedule

    assert Path(i1_policy.__file__).resolve() == candidate / "i1_policy.py"
    assert Path(i1_schedule.__file__).resolve() == candidate / "i1_schedule.py"
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    result = {
        "candidate_sha256": {key: digest(candidate / key) for key in ("i1_policy.py", "i1_schedule.py")},
        "device": opts.device,
        "method": "Original successful send rows and seven preview pairs, fixed q and logged previous_sent at each selected frame. Candidate ACK timestamps refer to prior replay queries. No plant or actuation.",
        "clock": "Original first frame-to-send age, then within-session median send minus max(previous send, image time) by new/reused chunks. Last query may finish past archive. Measured predict_window time is reported separately.",
        "trials": [],
    }
    model = None
    current_sha = None
    for session in opts.session or SESSIONS:
        (path,) = (station.parent / "policy_runs").glob(f"20261207_{session}_*I1*.jsonl")
        header, start, sent, pairs, pixels, receipt = open_case(path)
        profile = header["policy"]
        if current_sha != profile["sha256"]:
            model = None
            model = i1_policy.I1Predictor(profile, device=opts.device)
            current_sha = profile["sha256"]
        sends = [r["send_started_ns"] for r in sent]
        old, costs, first_cost = baseline(model, pairs, pixels, sends, start)
        new = simulate(model, i1_schedule.latest_window, pairs, pixels, start, costs, first_cost)
        result["trials"].append(
            {
                "session": session,
                "group": profile["group"],
                "ema_sha256": current_sha,
                "source": receipt,
                "recorded": old,
                "candidate_open_loop": new,
                "clock_cost_ms": {
                    k: round(v / 1e6, 3)
                    for k, v in [
                        ("first", first_cost),
                        ("rollout", costs[True]),
                        ("reuse", costs[False]),
                    ]
                },
            }
        )
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
