"""Load deployed ODE weights and replay lossless inputs without opening sensors."""
import hashlib
import json
import math
from pathlib import Path
import sys
import time


def replay(console, archive, count):
    sys.path.insert(0, str(console))
    import cv2
    import runner

    started = time.monotonic()
    model = runner.load_policy(runner.PROFILES[runner.NATIVE_SIX])
    load_ms = round((time.monotonic() - started) * 1000, 1)
    rows = []
    with (archive / "inputs.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["mode_at_query"] != "preview":
                break
            rows.append(row)
            if len(rows) == count:
                break
    assert len(rows) == count
    ready = equivalent = 0
    max_joint = max_jaw = 0.
    last_stamp = None
    for row in rows:
        stamp = row["stamp"]
        if last_stamp is not None and stamp - last_stamp > 70_000_000:
            model.history.clear()
        last_stamp = stamp
        frame = cv2.imread(str(archive / row["images"]["model"]))
        assert frame is not None
        pixels = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        assert pixels.shape == (192, 416, 3)
        output = model.predict_recorded(
            pixels, dict(q=row["q"], mode_at_query="preview", execution=0), stamp
        )
        if not model.trace["ready"]:
            continue
        ready += 1
        differences = [abs(obs - recorded) for obs, recorded in zip(output, row["p"])]
        max_joint = max(max_joint, math.degrees(max(differences[:6])))
        max_jaw = max(max_jaw, differences[6])
        equivalent += max(differences) <= 1e-5
    assert ready and ready == equivalent, (ready, equivalent, max_joint, max_jaw)
    source_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(session=archive.name, rows=count, ready=ready, equivalent=equivalent,
                max_joint_difference_deg=max_joint, max_jaw_difference_mm=max_jaw,
                model_and_warmup_ms=load_ms, source_sha256=source_sha256)


if __name__ == "__main__":
    result = replay(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), 32)
    Path(sys.argv[3]).write_text(json.dumps(result,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result))
