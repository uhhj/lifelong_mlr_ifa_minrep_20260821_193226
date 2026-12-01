"""Recompute wrist evidence from saved execution images, with original gate semantics."""

from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract(work, station, run):
    from b1_alignment_gate import wrist_block
    from b1_height_preview import HeightObserver

    log = work / "policy_runs" / (run+".jsonl")
    rows = [json.loads(line) for line in log.read_bytes().splitlines()]
    header = rows[0]
    front = header["policy"]
    [kin] = [work / file for file, sha in front["alignment"]["files"].items()
             if file.endswith("/fit_gripper.py") and digest(work / file) == sha]
    spec = importlib.util.spec_from_file_location("wrist_handover_fk", kin)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    observer = HeightObserver(front["sha256"])
    cal = station / "b1_coupled_calibration.json"
    table = np.asarray(json.loads(cal.read_bytes())["overhead_matrix"])
    capture = log.parent / header["capture_dir"]
    frames = []
    saved = None
    original = observer.memory.update

    def inspect(*args, **kwargs):
        nonlocal saved
        saved = original(*args, **kwargs)
        return saved

    observer.memory.update = inspect
    start = next(row["mono_ns"] for row in rows if row["event"] == "gripper_stable")
    for row in (r for r in rows if "sent" in r):
        visual = row["grasp_alignment"]
        q, xyz, stamp = row["q"], row["tip_xyz_mm"], row["stamp"]
        rot = model.flange(np.degrees(q[:6]))
        block_uv = visual.get("block_uv")
        world = np.r_[block_uv, 1.] @ table if block_uv is not None else None
        distance = float(np.linalg.norm(world-xyz[:2])) if world is not None else None
        frame = dict(stamp=stamp, t=(stamp-start)/1e9, q=q, at_send=row["measured_at_send"], sent=row["sent"], xyz=xyz,
                     up=rot[2,:3].tolist(), block=world.tolist() if world is not None else None,
                     distance=distance, aligned=False, wrist_ok=False, source=None, support=None,
                     actual_close_intent=row["close_intent"], note="far", side=visual.get("confirmed_side"))
        if distance is not None and distance <= 20:
            image = cv2.imread(str(capture / row["images"]["model"]))
            assert image is not None and image.shape == (480,1280,3)
            wrist = np.ascontiguousarray(image[:, 640:])
            stock = wrist_block(wrist)
            face = observer.visible_face(wrist)
            vision = dict(visual, distance_mm=distance, wrist_box=stock)
            output = observer.update(stamp, wrist, q, rot, xyz, vision, (observer.edge_data(wrist), face))
            accepted, _, _, support = saved
            frame.update(aligned=output["aligned"], wrist_ok=output["wrist_ok"], source=output["wrist_source"],
                         stock=list(stock) if stock is not None else None, face=face.tolist() if face is not None else None,
                         support=support.tolist() if support is not None and not accepted else None,
                         note=output["wrist_evidence"], height=output["relative_height_mm"],
                         image_sha256=digest(capture / row["images"]["model"]))
        frames.append(frame)
    return dict(main_sha256=digest(log), calibration_sha256=digest(cal), kin_sha256=digest(kin),
                counts=Counter(r["note"] for r in frames), frames=frames)


if __name__ == "__main__":
    work, *runs = sys.argv[1:]
    work = Path(work)
    station = work / "piper_test_console_pika_b1_full_v1"
    sys.path.insert(0, str(station))
    cv2.setNumThreads(1)
    print(json.dumps({run: extract(work, station, run) for run in runs}, separators=(",", ":"), allow_nan=False))
