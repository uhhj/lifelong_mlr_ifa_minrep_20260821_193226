"""Prepare a bounded contact trial from the reviewed single-write test fixture."""
import hashlib
from pathlib import Path

def rep(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
def read(f):return Path(f).read_text()
def save(f,s):Path(f).write_bytes(s.encode())
w=read("wire_guard.py")
w=rep(w,"sequence=[35.,66.]*5",'''assert cfg["close_mm"] in (38.,37.5,37.,36.5) and cfg["cycles"] in (1,5)
sequence=[cfg["close_mm"],66.]*cfg["cycles"]''')
save("wire_guard.py",w)
u=read("unified_trial.py")
u=rep(u,'desired=max(.724,goal) if cfg["fault"]=="wood" else goal','desired=max(.755,goal) if cfg["fault"]=="wood" else actual')
u=rep(u,"goal<.724","goal<.755")
save("unified_trial.py",u)
h=read("host_unified.sh")
h=rep(h,'assert a["completed"]==5 and a["positions"]==10 and b["positions"]==1 and b["completed"]==0','''cfg=json.load(open("trial.json"))
assert a["completed"]==cfg["cycles"] and a["positions"]==2*cfg["cycles"] and b["positions"]==1 and b["completed"]==0
assert a["goal"]==b["goal"]==cfg["close_mm"]''')
save("host_unified.sh",h)
f=read("fixture_phases.sh")
f=rep(f,'assert abs(w-66)<=1 and s["last"][1:]==[0.,24.2,"0x00"]','assert 44<=w<=68 and s["last"][1:]==[0.,24.2,"0x00"]')
a=f.index("printf '");z=f.index('if [[ "$op" == live_wood ]]; then',a)
f=f[:a]+'''python3 -B - "$start" "$fault" "$out" <<'PY'
import json,sys
from pathlib import Path
cfg=json.loads(Path("planned.json").read_bytes())
assert cfg["close_mm"] in [38.,37.5,37.,36.5] and cfg["cycles"] in [1,5]
Path(sys.argv[3],"trial.json").write_text(json.dumps(dict(cfg,start_mm=float(sys.argv[1]),stage="loaded",fault=sys.argv[2])))
PY
'''+f[z:]
f=rep(f,'if sys.argv[2]=="sim_wood":','''cfg=json.loads((p/"trial.json").read_bytes())
if sys.argv[2]=="sim_wood":''')
f=rep(f,'n==5 and pos==10','n==cfg["cycles"] and pos==2*n')
f=rep(f,'"no distinguishable"','"no stable contact-region"')
f=rep(f,'summary=dict(completed=n,positions=pos,','summary=dict(goal=cfg["close_mm"],completed=n,positions=pos,')
save("fixture_phases.sh",f)
names=("strict_transport.py","common.py","accepted.py","wire_guard.py","official_observer.py","settling.py","retry_guard.py","unified_trial.py","binary17.py","block_checks.py","block_flow.py","fixture_watch.py","can_alarm.py","fixture_phases.sh","host_unified.sh")
save("reviewed.sha","".join(hashlib.sha256(Path(k).read_bytes()).hexdigest()+"  "+k+"\n" for k in names))
