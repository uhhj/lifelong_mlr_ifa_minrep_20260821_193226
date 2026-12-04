"""Replay the deployed Session.prediction entry point without opening any devices."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
root, log_file, expected = map(Path,sys.argv[1:])
sys.path.insert(0,str(root))
import runner
class NoDevice:
    def __getattr__(self,name):raise AssertionError("device access: "+name)
lines=[json.loads(x) for x in log_file.open()]
results=json.loads(expected.read_bytes())
out=[]
session=runner.Session(SimpleNamespace(active=False),NoDevice(),out.append,0,profile=lines[0]["policy"])
for r in lines:
    if (r["event"],r.get("mode"))!=("prediction","execute"):continue
    pkt={k:r[k] for k in ("stamp","p","q","full")}
    session.requested=pkt["stamp"]
    session.prediction(pkt,pkt["stamp"]+1)
assert len(out)==448 and all(r["mode"]=="preview" and r["pika_17_preview"]["physical_release_confirmed"] is None for r in out)
edges=[(i,r["pika_17_preview"]["virtual_goal_mm"]) for i,r in enumerate(out) if r["pika_17_preview"]["virtual_goal_mm"] is not None]
assert edges==[(r["frame"],r["mm"]) for r in results["configured"]]
print(json.dumps(dict(preview_frames=len(out),virtual_edges=edges,actuator_calls=0)))
