"""Recompute the Pika range fault from the archived samples and the frozen guard."""

import ast
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def read(path):
    return json.loads(path.read_bytes())


def check(root):
    run = read(root / "b1_field_run_1201_private.json")["execution"]
    clip = read(root / "b1_field_1201_clip_private.json")
    replay = read(root / "b1_field_run_1201_height_replay_private.json")
    installed = read(root / "b1_height_preview_1201/installed_private.json")
    hold = run["stop_feedback"]
    stops = hold["near_stop"]
    [bad] = [i for i, frame in enumerate(stops) if frame["width_mm"] < 0]
    samples = stops[bad-1:bad+2]
    [original] = clip["bad_frames"]
    assert json.loads(original["usb_frame"])["motor"]["Position"] == samples[1]["position"] == -2
    assert samples[0]["position"] == samples[2]["position"] == 1.1654
    assert all(r["speed"] == 0 and r["voltage_v"] == 24.2 and r["status"] == 64 for r in samples)
    assert run["width_goals"] == [] and run["close_intent_frames"] == run["longest_aligned"] == 0
    assert run["paired_matched"] == run["sent"] == replay["frames"] == 72
    assert replay["observer_sha256"] == installed["hashes"]["b1_height_preview.py"]

    source = root / "gate1127/original/manual_sdk.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == installed["unchanged"]["manual_sdk.py"]
    names = {"FRAME_CONFIRM_S", "ZERO_MIN_JUMP_MM", "FRAME_RETURN_BAND_MM"}
    funcs = {"validate_known", "validate", "checked_feedback"}
    parsed = ast.parse(source.read_text(encoding="utf-8"))
    nodes = [node for node in parsed.body if (isinstance(node, ast.FunctionDef) and node.name in funcs)
             or (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in names for t in node.targets))]
    assert len(nodes) == len(funcs) + len(names)
    scope = {"time": SimpleNamespace(monotonic=lambda: 0.0)}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),source.name,"exec"),scope)
    verify = scope["checked_feedback"]
    timing = [(r["at_ms"] / 1000,r["width_mm"],r["voltage_v"],r["status"]) for r in samples]
    args = (-1.0,*hold["bounds_mm"],(64,),[])
    try:
        verify(timing, *args)
    except ValueError as exc:
        assert run["end"].startswith(str(exc))
        error = str(exc)
    else:
        raise AssertionError("Recorded negative-width frame was accepted")

    normal, pending = verify([timing[0], timing[2]], *args)
    assert len(normal) == 2 and not pending
    return dict(negative_frame=samples, inferred_guard_error=error, stable_pair_passed=True,
                raw_frames_reviewed=hold["count"], old_grasp_phases=run["phases"],
                observed_usb_indicators=clip["kernel"], new_height_replay=replay)


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1])), indent=2, allow_nan=False))
