"""Recompute concurrency from controller intervals and check row provenance."""
import json
from datetime import datetime as dt
from itertools import combinations
from pathlib import Path
from statistics import mean

p = Path(__file__).resolve().parent
d = json.loads((p / "intervals.json").read_text())
pre = json.loads((p.parent / "mlr_ifa_reproduction_audit_20261107/AUDIT.json").read_text(encoding="utf-8-sig"))
rows = (p.parent / "debr_ex_diagnostics_20261227/cases.jsonl").read_text(encoding="utf-8-sig").splitlines()
al = [r for r in map(json.loads, rows) if r.get("group") == "Random"]
assert len(al) == 6 and {r["report"] for r in al} == {d["aligned_REPORT_sha256"]}
for label, results, expected in [
    ("pre", {k:r["metrics"]["AUC"]["percent"] for k,r in pre["results"].items() if k in {v[0] for v in d["pre"]}}, [68.3,76.4]),
    ("aligned", {f'{r["suite"]}_{r["seed"]}':r["metrics"]["AUC"] for r in al}, [82.2,79.8])
]:
    runs = d[label]
    assert sorted(k for k,a,b,rc,*_ in runs if rc == 0) == sorted(results)
    intervals = [(k,dt.fromisoformat(a),dt.fromisoformat(b)) for k,a,b,*_ in runs]
    assert all(a < b for k,a,b in intervals)
    assert [round(mean(results[f"{s}_{i}"] for i in (41,42,43)),1) for s in ("OBJECT","GOAL")] == expected
    max_live = max(sum(x<=a<y for _,x,y in intervals) for _,a,_ in intervals)
    pairs = [(k,l,max(a,x),min(b,y)) for (k,a,b),(l,x,y) in combinations(intervals,2) if max(a,x)<min(b,y)]
    assert (max_live,len(pairs)) == ((1,0) if label=="pre" else (2,3))
    print(label,expected,max_live)
    for (k,l,a,b),(f,t,n,total) in zip(pairs,d["gpu_overlap"]):
        assert a<=dt.fromisoformat(f)<=dt.fromisoformat(t)<=b and n>0 and total==4
        print(k,l,b-a,n)
