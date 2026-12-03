"""Check the installed width guard against a stuck-width counterfactual, with no I/O to devices."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import time


def checked_functions(source):
    # Load only pure validation code from the identified deployment, without importing its driver.
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in {"validate_known", "validate", "checked_feedback"}]
    scope = {"math": math, "time": time}
    exec(compile(tree, "<installed-width-checks>", "exec"), scope)
    return scope["checked_feedback"]


def replay(trace, sdk, limits):
    sdk_bytes = sdk.read_bytes()
    assert hashlib.sha256(sdk_bytes).hexdigest() == "f3ea3a6718fbe07481a620b8593d86bedf4b71a64cad5f852b4ad6f37e978b22"
    assert hashlib.sha256(limits.read_bytes()).hexdigest() == "c6f4a9431d7ab638472778b4d10f93776724c1e462a76d05feadfe78f03cf151"
    names = {}
    exec(compile(limits.read_bytes(), "<installed-limits>", "exec"), names)
    limit = names["PIKA_TRACKING_LIMIT_MM"]
    check = checked_functions(sdk_bytes)
    data = trace.read_bytes()
    events = list(map(json.loads, data.splitlines()))
    writes = [r for r in events if r["event"] == "pika_target_write_end" and r["outcome"] == "sent"]
    arm = [r for r in events if r["event"] == "arm_target_sent"]
    frames = [f for r in events if r["event"] == "pika_usb_read" for f in r["frames"]]
    first = next(r["mono_ns"] for r in events if r["event"] == "pika_target_write_start")
    initial = next(f for f in reversed(frames) if f["rx_ns"] < first and f["width_mm"] is not None)
    frozen = initial["width_mm"]
    after = [f for f in frames if writes[0]["mono_ns"] < f["rx_ns"] <= writes[-1]["mono_ns"]]
    assert all(a["mono_ns"] < b["mono_ns"] for a, b in zip(writes, writes[1:]))
    checked = 0
    for i, write in enumerate(writes):
        end = writes[i + 1]["mono_ns"] if i + 1 < len(writes) else writes[-1]["mono_ns"]
        rows = [(f["rx_ns"] / 1e9, frozen, initial["voltage_v"], initial["status"])
                for f in after if write["mono_ns"] < f["rx_ns"] <= end]
        goal = write["goal_mm"]
        accepted, pending = check(rows, -1, max(0, goal-limit), min(names["PIKA_MAX_WIDTH_MM"], goal+limit),
                                  (64,), [], review_negative=True)
        assert accepted == rows and not pending
        checked += len(accepted)
    assert checked == len(after) and checked > 0
    groups = [[f for f in arm if f["prediction_ns"] == w["prediction_ns"]] for w in writes]
    assert all(len(group) == 3 and max(f["mono_ns"] for f in group) < w["mono_ns"]
               for group, w in zip(groups, writes))
    return dict(trace_sha256=hashlib.sha256(data).hexdigest(), position_requests=len(writes),
                arm_frames_recorded=len(arm), arm_frames_per_target=3, frozen_width_mm=round(frozen, 4),
                width_limit_mm=limit, largest_goal_to_frozen_width_mm=round(max(abs(w["goal_mm"]-frozen) for w in writes),4),
                accepted_counterfactual_feedback=checked, first_to_last_write_ms=round((writes[-1]["mono_ns"]-writes[0]["mono_ns"])/1e6,3),
                scope="Changing width to a constant and preserving fresh healthy state evaluates the width checks only. Arm frames are from the original recording.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("trace", "sdk", "limits"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    print(json.dumps(replay(a.trace, a.sdk, a.limits), indent=2))
