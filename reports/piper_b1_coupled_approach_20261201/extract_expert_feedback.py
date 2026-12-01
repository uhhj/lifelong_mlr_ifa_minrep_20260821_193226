"""Read six-axis feedback and grasp reference from previously archived demonstrations."""

import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return json.loads(path.read_bytes())


work = Path(sys.argv[1])
batch = work / "batches" / "B1_20261123"
selection = read(work / "offline_diagnostics/b1_ode_lerobot_20261123/selection.json")
ranking = {row["id"]: batch / row["source"] / "alignment.jsonl" for row in selection["ranking"]}
available = {path.parent.name: path for path in batch.rglob("alignment.jsonl")}
result = {}
for group, names in read(Path(sys.argv[2])).items():
    records = result[group] = {}
    for name in names:
        if group == "archive":
            path = work / "recordings" / name / "alignment.jsonl"
        else:
            path = ranking.get(name) or available[name]
        data = path.read_bytes()
        rows = [json.loads(line) for line in data.splitlines()]
        values = []
        for row in rows:
            feedback = row.get("feedback")
            if feedback and feedback.get("joints_rad") is not None and feedback.get("gripper_mm") is not None:
                values.append([row["sample_monotonic_ns"], *feedback["joints_rad"], feedback["gripper_mm"]])
        records[name] = dict(rows=values, alignment_sha256=hashlib.sha256(data).hexdigest())
print(json.dumps(result, separators=(",", ":"), allow_nan=False))
