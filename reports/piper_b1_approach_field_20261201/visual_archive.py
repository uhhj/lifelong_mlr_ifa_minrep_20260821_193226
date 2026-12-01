"""Sample archived paired camera frames for the B1 approach diagnosis."""

import base64
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np


work, run = Path(sys.argv[1]), sys.argv[2]
logs = work / "policy_runs"
data = (logs / (run + ".jsonl")).read_bytes()
events = [json.loads(line) for line in data.splitlines()]
sent = [r for r in events if r.get("sent")]
path = logs / events[0]["capture_dir"]
t0 = next(r["mono_ns"] for r in events if r["event"] == "gripper_stable")
panels = []
references = []
for index in (0, 64, 87, 104, 147, 187):
    r = sent[index]
    img_path = path / r["images"]["model"]
    image = cv2.imread(str(img_path))
    assert image is not None and image.shape == (480, 1280, 3)
    references.append(dict(index=index, relative_s=(r["stamp"]-t0)/1e9,
                           sha256=hashlib.sha256(img_path.read_bytes()).hexdigest()))
    board = cv2.resize(image, (640, 240), interpolation=cv2.INTER_AREA)
    cv2.rectangle(board, (0, 0), (195, 21), (42, 42, 42), -1)
    cv2.putText(board, f"#{index+1} | {(r['stamp']-t0)/1e9:.2f} s", (7, 15),
                cv2.FONT_HERSHEY_SIMPLEX, .52, (245, 245, 245), 1, cv2.LINE_AA)
    panels.append(board)
    if index == 187:
        ok, wrist = cv2.imencode(".jpg", image[:, 640:], [cv2.IMWRITE_JPEG_QUALITY, 96])
        assert ok
board = np.vstack([np.hstack(panels[i:i+2]) for i in (0, 2, 4)])
ok, collage = cv2.imencode(".jpg", board, [cv2.IMWRITE_JPEG_QUALITY, 93])
assert ok
print(json.dumps(dict(log_sha256=hashlib.sha256(data).hexdigest(), references=references,
    board=base64.b64encode(collage).decode(), wrist=base64.b64encode(wrist).decode())))
