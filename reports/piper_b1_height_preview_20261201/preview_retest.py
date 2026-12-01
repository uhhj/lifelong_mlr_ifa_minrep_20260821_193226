"""Test the installed-preview logic using frozen frames and real archive code without devices."""

from collections import deque
import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def observed_msg(row, full=True):
    stamp = row["stamp"]
    q = [0.0] * 6 + [row["width"]]
    return dict(stamp=stamp, q=q, p=q, full=full, tip_xyz_mm=[0, 0, row["z_mm"]],
                close_intent=row["intent"], height_observation=dict(stamp=stamp, aligned=row["shared"],
                    height_source=row["height_qualification"], relative_height_mm=row["estimated_height_mm"],
                    wrist_source=row["source"]))


def state_replay(root):
    from b1_height_preview import PreviewGate

    trace = read(root / "b1_shared_height_final_trace_private.json")
    prior = read(Path(__file__).resolve().parents[1] / "piper_b1_shared_grasp_height_20261130/outcomes.json")
    total = 0
    for group, episodes in trace.items():
        for ep, rows in episodes.items():
            logged = []
            gate = PreviewGate(logged.append, 100_000_000)
            last = 0
            for row in rows:
                stamp = row["stamp"]
                gate.observe(observed_msg(row), stamp + 35_000_000, stamp, last)
                last = stamp
            emitted = [r for r in logged if r["virtual_close_mm"] is not None]
            expected = prior["results"][group]["cases"][ep]["frame"]
            assert [r["stamp"] for r in emitted] == [r["stamp"] for r in rows if r["frame"] == expected]
            total += len(emitted)

    target = {r["frame"]: r for r in trace["archive"]["20261120_161425_4162682"]}
    def check_subset(frames, *, age_ns=35_000_000, gap=False, missing=False):
        log = []
        gate = PreviewGate(log.append, 100_000_000)
        previous = 0
        for index, frame in enumerate(frames):
            msg = observed_msg(target[frame])
            if gap and index > 0:
                msg["stamp"] += 51_000_000
                msg["height_observation"]["stamp"] = msg["stamp"]
            if missing and index == 1:
                msg.pop("height_observation")
            stamp = msg["stamp"]
            gate.observe(msg, stamp + age_ns, stamp, previous)
            previous = stamp
        return [r["virtual_close_mm"] for r in log]

    assert check_subset(range(100, 103)) == [None, None, None]
    assert check_subset(range(112, 115), age_ns=100_000_000) == [None, None, 35]
    assert check_subset(range(112, 115), age_ns=100_000_001) == [None, None, None]
    assert check_subset(range(112, 115), gap=True) == [None, None, None]
    assert check_subset(range(112, 115), missing=True) == [None, None, None]
    return dict(episodes=52, virtual_closes=total, high_frames=[100, 101, 102], ready_frames=[112, 113, 114],
                emitted_on_third_only=True, age_100ms_passed=True, age_100ms_plus_1ns_blocked=True,
                gap_resets=True, missing_evidence_resets=True)


def archived_faults(root):
    import capture
    import numpy as np

    archive_source = root / "b1_exec_chain_field_v2_private.json"
    field = read(archive_source)
    assert sha(Path(capture.__file__)) == field["live_hashes"]["capture.py"]
    failure = field["trials"][0]["timing"]
    clock = SimpleNamespace(ns=0)
    events, indexed = [], []

    class Future:
        def result(self):
            events.append("wait_for_writer")
            clock.ns = round(failure["last_image_mtime_from_sample_ms"] * 1e6)
            return {"model": "fixture.bmp", "scene": "fixture.bmp"}

    def predict(pixels, q):
        events.append("forecast_finished")
        clock.ns = round(failure["inference_from_sample_ms"] * 1e6)
        return [0.0] * 7

    model = SimpleNamespace(history=deque(range(8), maxlen=8), predict_pixels=predict)
    store = capture.FrameArchive(Path("unused"))
    store.writer = SimpleNamespace(submit=lambda *args: Future())
    store.index = SimpleNamespace(write=lambda line: indexed.append(json.loads(line)))
    with patch.object(capture, "time", SimpleNamespace(monotonic_ns=lambda: clock.ns)):
        frame = dict(sequence=1, host_monotonic_ns=0, read_started_monotonic_ns=0)
        store.predict(model, [frame, frame], np.empty((0,)), dict(q=[0.0]*7, feedback_ns={}, mode_at_query="preview"), 0)
    assert indexed[0]["predicted_ns"] == 35_159_000 and clock.ns == 107_574_000
    assert events == ["forecast_finished", "wait_for_writer"]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_b1_execution_chain_20261130"))
    from recompute import verify_usb_guard
    usb = verify_usb_guard(root, field, field["trials"][1])
    return dict(archive=dict(forecast_ms=35.159, writer_completes_ms=107.574,
                             production_dispatch_after_wait=True, real_stop_ms=failure["stop_from_sample_ms"]),
                pika=dict(single_zero_recovered=usb["isolated_zero_with_valid_return_recovered"],
                          consecutive_zeros_blocked="0.00 mm" in usb["actual_pair_raises"],
                          confirmation_limit_ms=usb["confirmation_limit_ms"]))


def unchanged_guards(root, payload):
    base = root / "gate1127/round_1128/station/runner.py"
    before, after = [ast.parse(p.read_text(encoding="utf8")) for p in (base, payload / "runner.py")]
    for label in ("SAFETY_NS", "FRESH_NS"):
        original, installed = [next(n for n in s.body if isinstance(n, ast.Assign) and
                                    any(isinstance(t, ast.Name) and t.id == label for t in n.targets))
                               for s in (before, after)]
        assert ast.dump(original) == ast.dump(installed)
    read_stop = lambda tree: [n for node in tree.body if isinstance(node, ast.FunctionDef) and node.name=="guard"
                              for n in ast.walk(node) if isinstance(n, ast.Try) and n.finalbody]
    old_stop, new_stop = [read_stop(tree) for tree in (before, after)]
    assert len(old_stop) == len(new_stop) == 1
    assert [ast.dump(n) for n in old_stop[0].finalbody] == [ast.dump(n) for n in new_stop[0].finalbody]
    sessions = [next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name=="Session") for tree in (before,after)]
    assert ast.dump(sessions[0]) == ast.dump(sessions[1])
    return dict(original_actuation_class=True, original_stop_path=True, freshness_ms=100, watchdog_ms=500)


if __name__ == "__main__":
    root, payload = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path[:0] = [str(payload), str(root / "gate1127/candidate"), str(root / "gate1127/original")]
    print(json.dumps(dict(replay=state_replay(root), faults=archived_faults(root), guards=unchanged_guards(root, payload)), indent=2))
