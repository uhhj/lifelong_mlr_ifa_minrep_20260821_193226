"""Paced replay through the I1 camera loop and real archive, without hardware."""

import json
import sys
import tempfile
import time
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from replay import ROLES, SESSIONS, event_summary, isolate, open_case, stats


class Finished(Exception):
    pass


def main():
    station = Path(sys.argv[1]).resolve()
    stage = Path(__file__).resolve().parent
    sys.path[:0] = [str(stage), str(station)]
    isolate()
    import i1_policy
    import runner
    from bus import bounded_target
    from capture import FrameArchive
    from i1_schedule import WindowArchive, latest_window, seq_of, stamp_of

    assert Path(runner.__file__).resolve() == stage / "runner.py"
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    runs = []
    model = None
    key = None
    for session in SESSIONS:
        (path,) = (station.parent / "policy_runs").glob(f"20261207_{session}_*I1*.jsonl")
        header, start, old, pairs, pixels, _ = open_case(path)
        profile = header["policy"]
        if key != profile["sha256"]:
            model = None
            model = i1_policy.I1Predictor(profile, device="cuda")
            key = profile["sha256"]

        def run_one(model, pairs, pixels, path, old, start, session):
            model.reset_history()
            idx = {row["stamp"]: k for k, row in enumerate(pairs)}
            groups = [[], []]
            lookup = {}
            for i, row in enumerate(pairs):
                scene = cv2.imread(str(path.with_suffix("") / row["images"]["scene"]))
                for j, view in enumerate(np.split(scene, 2, axis=1)):
                    frame = dict(row["cameras"][ROLES[j]], image=view)
                    groups[j].append(frame)
                    lookup[id(view)] = (i, j)

            def prepare(views):
                # Include resize costs, but feed the lossless recorded input (the
                # full-size scene JPEG alone would introduce a second compression).
                i1_policy.I1Predictor.prepare_views(views)
                return np.stack([pixels[lookup[id(view)]] for view in views])

            model.prepare_views = prepare
            times = [[x["host_monotonic_ns"] for x in group] for group in groups]
            visible = [None, None]

            def clock():
                return pairs[7]["stamp"] + time.monotonic_ns() - base

            def feed(j):
                n = bisect_right(times[j], clock())
                visible[j] = groups[j][max(0, n - 60) : n]
                return tuple(visible[j])

            cameras = [SimpleNamespace(frames=lambda j=j: feed(j)) for j in range(2)]
            query = {}
            previous = pairs[7]["plan"]["previous_sent"]
            last = None
            last_time = start
            last_seq = (0, 0)
            selected, ages, chunks, outputs, sent, reasons, delta = [], [], [], [], [], [], []

            def send(_, msg):
                nonlocal last, previous, last_time, last_seq
                stamp = msg["stamp"]
                if msg["op"] == "query":
                    w = latest_window(visible, last_seq)
                    assert stamp == stamp_of(w[-1]) and len(w) == 8
                    # In these five records the paired cameras have unique matches.
                    i = idx[stamp]
                    assert (
                        stamp
                        == pairs[min(lookup[id(group[-1]["image"])][0] for group in visible)]["stamp"]
                    )
                    assert [stamp_of(p) for p in w] == [r["stamp"] for r in pairs[i - 7 : i + 1]]
                    last_seq = seq_of(w[-1])
                    query.update(
                        mode_at_query="execute",
                        execution=start,
                        previous_stamp=last,
                        previous_sent=previous,
                        q=pairs[i]["q"],
                        feedback_ns=pairs[i]["feedback_ns"],
                    )
                    return
                assert msg["op"] == "predict" and msg["full"]
                now = clock()
                plan = msg["i1_plan"]
                if plan["recomputed"]:
                    np.testing.assert_allclose(model.trace["anchor"], previous, atol=1e-6, rtol=1e-6)
                    reasons.append(plan["solve_reason"])
                assert plan["chunk_stamp"] == pairs[idx[stamp] - plan["offset"]]["stamp"]
                # Counterfactual commands do not have observed plant feedback.
                # Use ideal tracking for the rate limiter only. Model q is recorded.
                dt = (now - last_time) / 1e9
                raw = msg["p"]
                goal = bounded_target(
                    raw,
                    previous,
                    previous,
                    dt,
                    b3_tracking=True,
                    arm_only=True,
                    gripper_max_width_mm=100.0,
                )
                change = float(np.max(np.abs(np.degrees(np.subtract(goal, previous[:6])))))
                assert change <= 24 * min(dt, 0.05) + 1e-6
                delta.append(float(np.max(np.abs(np.degrees(np.subtract(goal, raw[:6]))))))
                previous = goal + [30.0 if raw[6] < 50 else 70.0]
                last, last_time = stamp, now
                selected.append(stamp)
                sent.append(now)
                ages.append(now - stamp)
                chunks.append(now - plan["chunk_stamp"])
                outputs.append(raw[6])
                if stamp == pairs[-1]["stamp"]:
                    raise Finished

            runner.send = send
            runner.receive = lambda _: dict(query)
            with tempfile.TemporaryDirectory(dir=stage) as td:
                root = Path(td) / "archive"
                with FrameArchive(root) as archive:
                    wrapper = WindowArchive(archive)
                    try:
                        base = time.monotonic_ns()
                        runner.infer_loop(None, cameras, model, wrapper, i1_native=True)
                    except Finished:
                        pass
                    finally:
                        wrapper.close()
                rows = list(map(json.loads, (root / "inputs.jsonl").read_bytes().splitlines()))
                checked = set()
                assert [x["stamp"] for x in rows] == selected
                for x in rows:
                    assert len(x["history"]) == 8 and [r["stamp"] for r in x["window"]] == x["history"]
                    for r in x["window"]:
                        st = r["stamp"]
                        if st not in checked:
                            view = cv2.imread(str(root / r["images"]["model"]))[:, :, ::-1]
                            assert np.array_equal(view, np.hstack(pixels[idx[st]]))
                            assert (root / r["images"]["scene"]).is_file()
                            checked.add(st)
            runs.append(
                dict(
                    session=session,
                    queries=len(rows),
                    windows_verified=len(rows),
                    archive_pairs=len(checked),
                    recorded_endpoints=len(old),
                    solves=dict(Counter(reasons)),
                    frame_age_ms=stats(ages),
                    chunk_age_ms=stats(chunks),
                    steps_clipped=sum(x > 0.001 for x in delta),
                    max_arm_correction_deg=round(max(delta), 4),
                    **event_summary(outputs, sent, start),
                )
            )

        run_one(model, pairs, pixels, path, old, start, session)
    print(
        json.dumps(
            {
                "method": "Paced GPU, prerecorded per-camera delivery and model PNG, real infer_loop and temporary archive. Mock IPC, cached images, recorded q, recursively bounded targets with ideal actuator tracking. No hardware.",
                "trials": runs,
            }
        )
    )


if __name__ == "__main__":
    main()
