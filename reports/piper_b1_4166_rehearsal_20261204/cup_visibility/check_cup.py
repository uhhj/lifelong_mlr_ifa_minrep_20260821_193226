"""Compare native overhead tensors before/after masking the cup in archived images."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np


def audit(trial, native_view, output):
    spec = importlib.util.spec_from_file_location("native_view", native_view)
    view = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(view)
    by_stamp = {}
    chunks = set()
    commands = 0
    with (trial / "inputs.jsonl").open("rb") as stream:
        for line in stream:
            row = json.loads(line)
            by_stamp[row["stamp"]] = row
            if row["mode_at_query"] == "execute":
                commands += 1
                chunks.add(row["plan"]["chunk_stamp"])
    stamps = sorted({s for c in chunks for s in by_stamp[c]["history"]})
    bottoms, change_counts, areas = [], [], []
    for stamp in stamps:
        row = by_stamp[stamp]
        pair = cv2.imread(str(trial / row["images"]["scene"]))
        assert pair is not None and pair.shape == (480,1280,3)
        overhead = pair[:, :640]
        # The fixed top-left patch contains the saturated yellow cup and gray tabletop.
        patch = overhead[:108, 20:125]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (10,100,45), (40,255,255))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        if n < 2:
            raise ValueError("no cup component in annotated patch")
        x,y,width,height,area = stats[1 + int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))]
        assert area > 450 and 22 < width < 95 and height > 24, (width, height, area)
        bottom = int(y+height-1)
        # Pad the colored body to include the edge; replacing its entire bounding
        # rectangle is a stronger test than removing yellow pixels alone.
        masked = overhead.copy()
        masked[max(0,y-3):y+height+3, max(0,20+x-3):20+x+width+3] = (0,0,0)
        changed = np.any(view.overhead_chw(overhead) != view.overhead_chw(masked), axis=0)
        bottoms.append(bottom)
        change_counts.append(int(changed.sum()))
        areas.append(int(area))
    result = {
        "execution_records": commands, "action_chunks": len(chunks),
        "unique_model_history_frames": len(stamps),
        "pre_execution_history_frames": sum(by_stamp[s]["mode_at_query"]!="execute" for s in stamps),
        "roi_xyxy": list(view.ROI), "overhead_size_wh": list(view.SIZE),
        "cup_body_bottom_y_range_px": [min(bottoms),max(bottoms)],
        "cup_color_component_area_px_range": [min(areas),max(areas)],
        "mask_padding_px": 3,
        "frames_with_changed_overhead_input": sum(c>0 for c in change_counts),
        "max_changed_input_pixel_count": max(change_counts),
        "native_preprocessor_sha256": hashlib.sha256(native_view.read_bytes()).hexdigest(),
    }
    output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result))

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("trial","native_view","output"):
        parser.add_argument(key,type=Path)
    audit(**vars(parser.parse_args()))
