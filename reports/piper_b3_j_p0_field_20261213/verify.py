"""Recompute the comparisons from the reviewed summary without raw media or weights."""
from pathlib import Path
import json
from statistics import mean
root=Path(__file__).resolve().parent
for path in root.glob("*.py"):
    compile(path.read_bytes(),path.name,"exec")
x=json.loads((root/"evidence.json").read_bytes())
r=x["runs"]
models=x["models"]["comparison"]
assert sum(s["steps"] for s in r[1:])==396
assert sum(s["blocks"] for s in r[1:])==51
assert r[1]["close"]["index"]==138 and not any(w["close"] for w in r[2:])
assert r[1]["closed_steps"]==7 and r[1]["width_writes"]==2
assert max(w["max_raw_sent_early_mm"] for w in r[1:])<=1.04
for k, s in enumerate(r):
    name="J35" if not k else "P10"
    pred=models[name]["runs"][k]
    assert models[name]["weight"]==s["weight"] and models[name]["max_mm"]<4e-5
    assert s["window_issues"]==0 and s["history_clear_at_start"]
    assert len(s["early_profile"])==7 and abs(s["side_shift48"]-s["early_profile"][-1][1])<=.011
    side=[z[0] for z in s["first6_side_raw_sent_measured"]]
    assert abs(mean(side)-pred["mean_6"][1]) < .006
    if k:
        assert all(v>0 for v in side) and models["J35"]["runs"][k]["mean_6"][1]<0
        assert x["models"]["exchanges"]["P10"][k-1]["width_ref"]["mean6"]>0
        assert pred["switches"]==([138] if k==1 else [])
assert [s["epoch"] for s in x["sweep"] if s["ref"]["pairs"]>0]==[5,10]
assert len(x["sweep"])==10
for i,key in [(1,"P10"),(6,"P35")]:
    s=x["sweep"][i]
    assert s["weight"]==models[key]["weight"]
    for u,v in zip(s["approach"],models[key]["runs"]):
        assert abs(u["side"]-v["mean_6"][1])<=.006
for a,b in zip(x["comparison"]["initial"][2]["observations"],x["comparison"]["initial"][3]["observations"]):
    assert b["qmax"]<=.043 and b["handle"][:2]==[0,0]
    assert [j-i for i,j in zip(a["indicator"],b["indicator"])]==[6,-53]
bus=x["comparison"]["bus"]
assert [round(v-u,3) for u,v in zip(bus["axis13_before"],bus["axis13_after"])]==[-8.021,8.226]
assert bus['peak_to_peak_deg']==[0,0]
assert x["training"]["stats"]["all"]["side_label"]["negative"]==1
print("Verified three trials, 396 steps, 51 blocks, 18 early directions, 10 checkpoints and four initial views.")
