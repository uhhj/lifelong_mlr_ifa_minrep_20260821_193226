import json,sys
from pathlib import Path
d=Path(sys.argv[1]);case=sys.argv[2];rc=int(sys.argv[3])
events=[json.loads(l) for l in (d/"sim.jsonl").read_bytes().splitlines()]
ops=[bytes.fromhex(h)[0] for _,h in json.loads((d/"sim_wire.json").read_bytes())]
assert ops.count(13)==ops.count(22)==ops.count(12)==0 and ops.count(11)==2
assert sum(e["event"]=="one_recovery" for e in events)==1
assert events[-2]["event"]=="disabled_confirmed"
if case=="sim_stall":
    assert rc!=0 and ops.count(23)==2 and events[-1]["reason"]=="target silent after single recovery"
else:
    assert rc==0 and ops.count(23)==42 and any(e["event"]=="endurance_completed" for e in events)
print(json.dumps(dict(case=case,positions=ops.count(23),speed_writes=0,recoveries=1,outcome=events[-1])))
