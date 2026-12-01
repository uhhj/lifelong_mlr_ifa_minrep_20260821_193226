"""Extract private replay inputs from two ended policy run archives."""

import hashlib
import json
from pathlib import Path
import sys


def case(path, bad_count):
    data = path.read_bytes()
    events = [json.loads(line) for line in data.splitlines()]
    assert events[-1]["event"] == "end"
    [trace] = [event for event in events if event["event"] == "pika_stop_trace"]
    frames = trace["frames"]
    indices = [index for index, row in enumerate(frames)
               if row.get("width_mm") is not None and row["width_mm"] <= 0]
    assert len(indices) == bad_count
    return dict(log_sha256=hashlib.sha256(data).hexdigest(), frames=frames[max(0, indices[0] - 8):indices[-1] + 8])


if __name__ == "__main__":
    negative, zeros = map(Path, sys.argv[1:])
    print(json.dumps(dict(negative=case(negative, 1), zeros=case(zeros, 2)), allow_nan=False))
