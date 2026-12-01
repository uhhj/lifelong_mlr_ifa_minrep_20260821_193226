"""Read archived B1 images, geometry, and the frozen wrist observations."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def get(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


work, name = Path(sys.argv[1]), sys.argv[2]
logs = work / "policy_runs"
run = logs / (name + ".jsonl")
data = [json.loads(line) for line in run.read_bytes().splitlines()]
header = data[0]
capture = logs / header["capture_dir"]
live = work / "piper_test_console_pika_b1_full_v1"
sys.path.insert(0, str(live))
from b1_height_preview import HeightObserver
from wrist_cue import table_direction

bundle = header["policy"]["alignment"]
[fk] = [work / path for path, digest in bundle["files"].items() if path.endswith("/fit_gripper.py") and sha(work / path) == digest]
spec = importlib.util.spec_from_file_location("fit_gripper", fk)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
calibrated = get(work / "offline_diagnostics/b1_vision_contrasts_20261124/final.json")
map_matrix = np.asarray(calibrated["geometry"]["table_map"])
camera = get(live / "wrist_camera.json")
observer = HeightObserver(header["policy"]["sha256"])
t0 = next(r["mono_ns"] for r in data if r["event"] == "gripper_stable")
old = []
cv2.setNumThreads(1)
with ThreadPoolExecutor(max_workers=2) as pool:
    for i, r in enumerate(row for row in data if row.get("sent") is not None):
        q = r["q"]
        stamp = r["stamp"]
        transform = module.flange(np.rad2deg(q[:6]))
        image = cv2.imread(str(capture / r["images"]["model"]))
        assert image.shape == (480,1280,3)
        wrist = image[:,640:].copy()
        jobs = (pool.submit(observer.edge_data,wrist), pool.submit(observer.visible_face,wrist))
        visual = r["grasp_alignment"]
        evidence = observer.update(stamp,wrist,q,transform,r["tip_xyz_mm"],visual,tuple(j.result() for j in jobs))
        mode = visual.get("confirmed_side")
        direction = table_direction(transform[:3,:3],camera,mode) if mode in ('left','right','bottom') else None
        mapped = np.r_[visual["block_uv"],1.] @ map_matrix
        old.append(dict(frame=i, stamp=stamp, elapsed_s=(stamp-t0)/1e9, xyz=r["tip_xyz_mm"], q=q,
                        baseline=r["sent"], opening=q[6], intent=r["close_intent"], old_pass=visual["aligned"],
                        overhead_delta_mm=(mapped-np.asarray(r["tip_xyz_mm"][:2])).tolist(), side=mode,
                        direction=direction.tolist() if direction is not None else None,
                        independent_wrist=evidence["wrist_ok"], height=evidence["relative_height_mm"],
                        height_valid=evidence["height_source"] is not None))
print(json.dumps(dict(log_sha256=sha(run), camera_sha256=sha(live/"wrist_camera.json"),
                      map_sha256=sha(work/"offline_diagnostics/b1_vision_contrasts_20261124/final.json"), rows=old),
                allow_nan=False, separators=(",", ":")))
