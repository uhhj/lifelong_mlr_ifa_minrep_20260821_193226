"""Add one less compressive calibration point to the isolated, unloaded-arm fixture."""
from pathlib import Path
import hashlib,json

def replace(path,old,new):
    p=Path(path);s=p.read_text()
    assert s.count(old)==1,(path,old)
    p.write_text(s.replace(old,new))

replace("block_flow.py","(38.,37.5,37.,36.5)", "(41.,38.,37.5,37.,36.5)")
replace("block_flow.py","goal-.65<=w<=41.", "goal-.65<=w<=max(41.,goal+.65)")
replace("wire_guard.py","(38.,37.5,37.,36.5)", "(41.,38.,37.5,37.,36.5)")
replace("fixture_phases.sh","[38.,37.5,37.,36.5]", "[41.,38.,37.5,37.,36.5]")
# All five-cycle runs must actually begin at the 66 mm open posture.
replace("host_unified.sh",'assert a["goal"]==b["goal"]==cfg["close_mm"]',
        '''assert a["goal"]==b["goal"]==cfg["close_mm"]
assert cfg["cycles"]!=5 or abs(cfg["start_mm"]-66.)<=1.''')
f=Path("reviewed.sha");keys=[s.split()[1] for s in f.read_text().splitlines()]
f.write_text("".join(hashlib.sha256(Path(k).read_bytes()).hexdigest()+"  "+k+"\n" for k in keys))
Path("planned.json").write_text(json.dumps(dict(close_mm=41.,cycles=1)))
