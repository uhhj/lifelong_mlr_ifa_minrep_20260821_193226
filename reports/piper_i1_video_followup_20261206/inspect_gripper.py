"""Recompute jaw positions at the reviewed end frames, using the exported sidecars."""

from hashlib import sha256
import json
from pathlib import Path
import sys

from inspect_training import MANIFEST


END_REVIEW = {"221641", "222056", "223021", "223307", "223332"}


def inspect(root):
    raw = (root / "manifest.json").read_bytes()
    if sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("The training manifest differs from the frozen export")
    result = []
    for e in json.loads(raw)["episodes"]:
        name = e["episode_id"]
        if name[9:15] not in END_REVIEW:
            continue
        raw = (root / e["episode_dir"] / "alignment.jsonl").read_bytes()
        if sha256(raw).hexdigest() != e["alignment_sha256"]:
            raise ValueError(f"Changed alignment in {name}")
        rows = list(map(json.loads, raw.splitlines()))
        head = e["source_rows_inclusive"][0]
        tail = []
        for i, r in enumerate(rows):
            source_row = i + head
            if i == len(rows)-1 or (name[9:15] == "223332" and source_row in (150, 156, 159, 161, 162, 166)):
                tail.append(dict(source_row=source_row, training_row=i,
                                 target_mm=r["target"]["gripper_mm"], feedback_mm=r["feedback"]["gripper_mm"]))
        window = rows[-23:]
        ranges = {kind: [min(r[kind]["gripper_mm"] for r in window), max(r[kind]["gripper_mm"] for r in window)]
                  for kind in ("target", "feedback")}
        result.append(dict(episode=name, source_rows_inclusive=e["source_rows_inclusive"],
                           last_23_ranges_mm=ranges, reviewed_rows=tail))
    return dict(manifest_sha256=MANIFEST, episodes=result)


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1])), indent=2))
