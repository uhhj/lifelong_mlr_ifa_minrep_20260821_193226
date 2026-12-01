"""Feed the latest field run's archived wrist frames through the read-only height observer."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import cv2
import numpy as np


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def replay(work, name):
    logs = work / "policy_runs"
    records = read(logs / f"{name}.jsonl")
    header = records[0]
    folder = logs / header["capture_dir"]
    policy = header["policy"]
    live = work / "piper_test_console_pika_b1_full_v1"
    sys.path.insert(0, str(live))
    from b1_height_preview import HeightObserver, PreviewGate

    matches = [(p, digest) for p, digest in policy["alignment"]["files"].items() if p.endswith("/fit_gripper.py")]
    (source, expected), = matches
    source = work / source
    assert hashlib.sha256(source.read_bytes()).hexdigest() == expected
    spec = importlib.util.spec_from_file_location("field_kinematics", source)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)

    observer = HeightObserver(policy["sha256"])
    result = []
    gate = PreviewGate(result.append, 100_000_000)
    modes, wrist_sources, reasons = Counter(), Counter(), Counter()
    eligible_with_intent, eligible_without_intent = 0, 0
    taken = [r for r in records if r.get("sent")]
    last_stamp = 0
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for original in taken:
            image = cv2.imread(str(folder / original["images"]["model"]))
            assert image is not None and image.shape == (480, 1280, 3)
            wrist = image[:,640:].copy()
            jobs = (pool.submit(observer.edge_data, wrist), pool.submit(observer.visible_face, wrist))
            q, stamp = original["q"], original["stamp"]
            pose = np.asarray(model.flange(np.rad2deg(q[:6])))
            evidence = observer.update(stamp, wrist, q, pose, original["tip_xyz_mm"],
                                       original["grasp_alignment"], tuple(job.result() for job in jobs))
            message = dict(original, height_observation=evidence)
            prospective = gate.observe(message, original["send_started_ns"], stamp, last_stamp)
            last_stamp = stamp
            modes[str(evidence.get("height_source"))] += 1
            wrist_sources[str(evidence.get("wrist_source"))] += 1
            reasons[str(evidence.get("reason"))] += 1
            if prospective["sample_eligible"]:
                eligible_with_intent += int(original["close_intent"])
                eligible_without_intent += int(not original["close_intent"])
    return dict(frames=len(taken), reasons=reasons, wrist_sources=wrist_sources, height_sources=modes,
                eligible_with_intent=eligible_with_intent, eligible_without_intent=eligible_without_intent,
                longest=max((r["aligned_ticks"] for r in result), default=0),
                virtual_goals=sum(r["virtual_close_mm"] is not None for r in result),
                observer_sha256=hashlib.sha256((live/"b1_height_preview.py").read_bytes()).hexdigest())


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1]), sys.argv[2]), ensure_ascii=False, indent=2))
