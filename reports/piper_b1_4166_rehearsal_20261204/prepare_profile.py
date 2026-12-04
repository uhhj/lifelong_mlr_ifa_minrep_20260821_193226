"""Record an expert start reference without changing the existing preview envelope."""
import json
from pathlib import Path
import sys
base, candidate, source = map(Path,sys.argv[1:])
profiles=json.loads((base/"profiles.json").read_bytes())
key="B1-native-roi74-six-20261204"
profile=profiles[key]
data=json.loads(source.read_bytes())
ref=next(e for e in data["near"] if e["id"]=="20261123_222344_1410381")
assert profile["sha256"]==data["live"]["weight"] and profile["execution_mode"]=="native_six"
bounds=profile["start_range"]
for i,deg in enumerate(ref["q0_deg"]):
    lo,hi=bounds[i]
    assert lo<=deg<=hi
assert bounds[-1][0] <= 65.5 <= bounds[-1][1]
profile["rehearsal_start_reference"]=dict(episode=ref["id"],joint_deg=[round(x,3) for x in ref["q0_deg"]],
    expert_tcp_z_mm=ref["z_mm"],center_uv=[247,342],expert_opening_mm=65.5)
(candidate/"profiles.json").write_bytes((json.dumps(profiles,indent=2,ensure_ascii=False)+"\n").encode())
