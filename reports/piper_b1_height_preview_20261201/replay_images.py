"""Feed the installed observer archived wrist images and synchronized replay metadata."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def replay(work, installed, probe):
    sys.path.insert(0, str(installed))
    import b1_height_preview as preview
    from b1_alignment_gate import wrist_block

    cv2.setNumThreads(1)
    outcomes = {}
    for ep, case in probe["cases"].items():
        choices = (work / "recordings" / ep, *sorted((work / "batches/B1_20261123").glob(f"*/{ep}")))
        folder = next(p for p in choices if (p / "episode0/camera/color/wrist").is_dir())
        if case["calibration"] == "archive":
            # A historical batch is validated independently. The installed calibration
            # remains the current batch's calibration throughout this replay.
            alt = SimpleNamespace(read_bytes=lambda: json.dumps(probe["archive_calibration"]).encode())
            with patch.object(preview, "Path", lambda _: SimpleNamespace(with_name=lambda n: alt)):
                observer = preview.HeightObserver(probe["profile"])
        else:
            observer = preview.HeightObserver(probe["profile"])
        entries = []
        gate = preview.PreviewGate(entries.append, 100_000_000)
        decisions, elapsed, last = {}, [], 0
        with ThreadPoolExecutor(max_workers=2) as pool:
            for r in case["rows"]:
                stamp = r["stamp"]
                image = cv2.imread(str(folder / "episode0/camera/color/wrist" / f"{stamp/1e9:.6f}.jpg"))
                assert image is not None and image.shape == (480, 640, 3)
                stock = wrist_block(image)
                transform = np.eye(4)
                transform[2, :3] = r["up"]
                q = [0.0] * 6 + [r["width"]]
                began = perf_counter_ns()
                jobs = (pool.submit(observer.edge_data, image), pool.submit(observer.visible_face, image))
                prepared = tuple(job.result() for job in jobs)
                visual = dict(stamp=stamp, distance_mm=10.0 if r["overhead"] else 30.0, wrist_box=stock)
                evidence = observer.update(stamp, image, q, transform, r["xyz"], visual, prepared)
                elapsed.append((perf_counter_ns() - began) / 1e6)
                msg = dict(stamp=stamp, q=q, p=q, full=True, tip_xyz_mm=r["xyz"], close_intent=r["intent"],
                           height_observation=evidence)
                event = gate.observe(msg, stamp+35_000_000, stamp, last)
                decisions[r["frame"]] = (msg, event)
                last = stamp
        fired = [j for j, (_, e) in decisions.items() if e["virtual_close_mm"] is not None]
        assert fired == [case["expected"]], (ep, fired, case["expected"])
        high = case.get("block_frames", [])
        assert all(not decisions[j][1]["sample_eligible"] for j in high)
        ready = case.get("test_ready_frames", [])
        if ready:
            fresh = preview.PreviewGate(lambda row: None, 100_000_000)
            goals, last = [], 0
            for j in ready:
                msg, _ = decisions[j]
                stamp = msg["stamp"]
                goals.append(fresh.observe(msg, stamp+35_000_000, stamp, last)["virtual_close_mm"])
                last = stamp
            assert goals == [None, None, 35]
        outcomes[ep] = dict(frames=len(decisions), first_virtual_frame=fired[0],
                            blocked_frames=high, arrived_frames=ready, observer_median_ms=round(median(elapsed), 2),
                            observer_p95_ms=round(float(np.quantile(elapsed,.95)),2),
                            source_at_close=decisions[fired[0]][0]["height_observation"]["wrist_source"])
    return outcomes


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1]), Path(sys.argv[2]), read(Path(sys.argv[3]))), indent=2))
