"""Check signed small-face observations against previously reviewed field views."""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from replay import RUNS, image, rows, prepare_wrist_observation
from small_face import SmallFaceTrack

labels = json.loads(Path(sys.argv[2]).read_text())
results = []
cv2.setNumThreads(1)
for i, stamp in enumerate(("195144", "195428", "195620")):
    path, = RUNS.glob(f"20261202_{stamp}_*_B1-ode74-relative-20261202.jsonl")
    main = rows(path)
    sent = [r for r in main if r.get("mode") == "execute" and "sent" in r]
    stable = next(r["mono_ns"] for r in main if r["event"] == "gripper_stable")
    counts = dict(total=len(sent), detected=0, right_reviewed=len(labels["right"][i]),
                  right_match=0, right_wrong=0, uncertain_reviewed=len(labels["uncertain"][i]),
                  uncertain_detected=0, hand_frames=0, hand_detected=0)
    tracker = SmallFaceTrack()
    for j, r in enumerate(sent):
        _, wrist = image(path.with_suffix(""), r)
        left, right, _ = prepare_wrist_observation(wrist)
        face = tracker.observe(r["stamp"], wrist, (left,right))
        hand = i == 2 and 4.20 <= (r["stamp"] - stable) / 1e9 <= 4.50
        counts["hand_frames"] += int(hand)
        if face is None:
            continue
        counts["detected"] += 1
        if j in labels["right"][i]:
            counts["right_match" if face[0][0] > np.mean([left[0],right[0]]) else "right_wrong"] += 1
        counts["uncertain_detected"] += int(j in labels["uncertain"][i])
        counts["hand_detected"] += int(hand)
    results.append(counts)
Path(sys.argv[3]).write_text(json.dumps(results, indent=2) + "\n")
print(results)
