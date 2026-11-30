"""Compute publishable evidence from a local archive and the read-only field audit."""

import ast
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from grasp_replay import read, replay, sha


def verify_usb_guard(root, field, incident):
    original = root / "gate1127/original"
    source = original / "manual_sdk.py"
    for path in (source, original / "b1_gripper.py", original / "capture.py"):
        assert sha(path) == field["live_hashes"][path.name]
    names = {"FRAME_CONFIRM_S", "ZERO_MIN_JUMP_MM", "FRAME_RETURN_BAND_MM"}
    functions = {"validate", "validate_known", "checked_feedback"}
    tree = ast.parse(source.read_text(encoding="utf8"))
    selected = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in functions) or (
        isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets))]
    assert len(selected) == len(names) + len(functions)
    clock = SimpleNamespace(monotonic=lambda: 0.0)
    safe_scope = {"time": clock}
    exec(compile(ast.Module(body=selected, type_ignores=[]), source.name, "exec"), safe_scope)
    guard = safe_scope["checked_feedback"]
    trace = incident["zero_trace"]
    assert [row["width_mm"] for row in trace] == [66.43479, 0.0, 0.0, 66.43479]
    assert [row["raw_position"] for row in trace] == [1.1642, 0.0, 0.0, 1.1642]
    assert all(row["speed"] == 0 and row["voltage_v"] == 24.2 and row["status"] == "0x40" for row in trace)
    assert incident["width_commands"] == 0
    measurements = [(r["from_stop_ms"] / 1000, r["width_mm"], r["voltage_v"], int(r["status"], 16))
                    for r in trace]
    lo, hi = incident["width_bounds_mm"]
    kept, pending = guard(measurements[:2], -1.0, lo, hi, (64,), [])
    assert kept == measurements[:1] and pending
    recovered = []
    kept, pending = guard([*measurements[:2], measurements[3]], -1.0, lo, hi, (64,), recovered)
    assert kept == [measurements[0], measurements[3]] and not pending
    assert len(recovered) == 1 and recovered[0]["kind"] == "zero"
    try:
        guard(measurements, -1.0, lo, hi, (64,), [])
    except ValueError as exc:
        error = str(exc)
        assert "0.00 mm" in error and incident["end"].startswith(error)
    else:
        raise AssertionError("Two consecutive zero values were accepted")
    return dict(waiting_for_single_zero_confirmation=True, isolated_zero_with_valid_return_recovered=True,
                actual_pair_raises=error, confirmation_limit_ms=25)


def recompute(root, field_path):
    field = read(field_path)
    assert all(field["live_source_checks"].values())
    timeout, usb, _ = field["trials"]
    evidence = timeout["timing"]
    assert evidence["distinct_history"] == 8 and evidence["undispatched"]
    assert evidence["camera_sequence_steps"] == {"external": 1, "wrist": 1}
    assert evidence["inference_from_sample_ms"] < 100 < evidence["last_image_mtime_from_sample_ms"]
    assert evidence["last_image_mtime_from_sample_ms"] <= evidence["stop_from_sample_ms"]
    assert all(all(trial["stop_results"].values()) for trial in field["trials"])
    assert "过期" in timeout["end"]
    result = replay(root, field)
    return dict(field=field, guard_replay=verify_usb_guard(root, field, usb), grasp=result)


if __name__ == "__main__":
    data = recompute(Path(sys.argv[1]), Path(sys.argv[2]))
    print(json.dumps(data, indent=2, allow_nan=False))
