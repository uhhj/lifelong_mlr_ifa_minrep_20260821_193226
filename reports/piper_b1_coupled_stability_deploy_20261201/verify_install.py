"""Verify B1 near/far routing and pair selection without opening a device."""

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(work, station, run):
    sys.path.insert(0, str(station))
    from b1_coupled_approach import tcp
    from b1_coupled_live import CoupledPredictor
    from b1_pairing import select_pair, stamp
    from b1_placement import B1Placement

    log = work / "policy_runs" / (run + ".jsonl")
    rows = [json.loads(row) for row in log.read_bytes().splitlines()]
    header = rows[0]
    field = next(row for row in rows if row.get("sent") is not None)
    profile = header["policy"]
    [path] = [work / path for path, digest in profile["alignment"]["files"].items()
              if path.endswith("/fit_gripper.py") and sha(work / path) == digest]
    spec = importlib.util.spec_from_file_location("field_flange", path)
    kin = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kin)
    q = field["q"]
    transform = kin.flange(np.degrees(q[:6]))
    tool = transform[:3, :3].T @ (field["tip_xyz_mm"]-transform[:3, 3])
    model = SimpleNamespace(history=range(8), trace={}, aligner=SimpleNamespace(flange=kin.flange, par={"tip": tool}),
                            chunk="old", last_result=None)

    def baseline(pixels, query, timestamp):
        model.trace = {}
        model.visual = dict(query["visual"], stamp=timestamp)
        return field["p"]

    def submit(fn, image):
        calls.append(fn.__name__)
        return SimpleNamespace(result=lambda: None)

    model.predict_recorded = baseline
    calls = []
    cfg_sha = sha(station / "b1_coupled_calibration.json")
    syntactic = ast.parse((station / "runner.py").read_bytes())
    assert any(isinstance(n, ast.Constant) and n.value == "fixed-z-bridge-v2" for n in ast.walk(syntactic))
    adapter = CoupledPredictor(model, profile["sha256"], cfg_sha, SimpleNamespace(submit=submit))
    visual = field["grasp_alignment"]
    query = dict(q=q, execution=1, previous_sent=q, previous_stamp=0, gripper_phase="approach", visual=visual)
    pixels = np.zeros((2, 480, 640, 3), dtype=np.uint8)
    start = field["stamp"]
    target = adapter.predict_recorded(pixels, query, start)
    phase = model.visual["coupled_approach"]
    assert phase["phase"] == "align_coarse" and not model.visual["aligned"] and not calls
    assert abs(tcp(target, kin.flange, tool)[0][2] - phase["locked_z_mm"]) < 1e-6
    assert np.max(np.abs(model.last_result-target)) < 1e-7

    xyz, _ = tcp(q, kin.flange, tool)
    overhead = (xyz[:2]+[2, 0]-adapter.table_map[2]) @ np.linalg.inv(adapter.table_map[:2])
    query["visual"] = dict(visual, block_uv=overhead.tolist(), confirmed_side=None)
    adapter.calibration["xy_fits"] = [dict(center=[0]*15, size=[1]*15, coef=[v]+[0]*15) for v in (2,0)]
    high = 11.0

    def wrist_evidence(stamp, wrist, q, transform, xyz, visual, prepared, *, include_geometry):
        return dict(geometry=dict(xyz=xyz, up=transform[2, :3].tolist(), source="direct",
                                  pixels=[280, 320, 110, 130, None, None]),
                    wrist_ok=True, overhead_ok=True, relative_height_mm=high, wrist_height_mm=high,
                    height_source=None if high > 7 else "primary", wrist_source="direct")

    adapter.observer.update = wrist_evidence
    gate = B1Placement()
    closures = []
    for n in range(1, 6):
        high = 11.0 if n <= 2 else 3.0
        now = start + n*33_000_000
        action = adapter.predict_recorded(pixels, query, now)
        if n <= 2:
            assert model.visual["coupled_approach"]["phase"] == "descend"
            assert abs(tcp(action, kin.flange, tool)[0][2]-xyz[2]+.5) < 1e-5
        closures.append(gate.next_goal(now, True, xyz, q[6], vision=model.visual))
    assert closures == [None, None, None, None, 35.0]
    carry = dict(query, gripper_phase="carrying")
    assert adapter.predict_recorded(pixels, carry, now+33_000_000) == field["p"] and model.chunk is None

    def frame(t):
        return {"host_monotonic_ns": t}

    groups = [[frame(start+35_386_129), frame(start+70_772_258)],
              [frame(start+29_000_000), frame(start+64_000_000)]]
    assert stamp(select_pair(groups, start, start+72_000_000))-start == 35_386_129
    assert stamp(select_pair(groups, start, start+90_000_000))-start == 70_772_258
    return dict(archive_sha256=sha(log), stage_lock=True, old_ack_uses_adapted_goal=True, far_wrist_jobs=0,
                synthetic_descent=True, three_frame_confirmation=True, carrying_passthrough=True,
                synthetic_bridge_and_stale_rejection=True)


if __name__ == "__main__":
    work, station, run = sys.argv[1:]
    print(json.dumps(check(Path(work), Path(station), run), sort_keys=True))
