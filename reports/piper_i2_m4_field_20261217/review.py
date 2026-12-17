"""Recompute counts and direction checks on sanitized key events."""
from pathlib import Path
import json
import math
here = Path(__file__).resolve().parent
for p in here.glob("*.py"):
    compile(p.read_bytes(), str(p), "exec")
d = json.loads((here / "evidence.json").read_bytes())
runs = d["sessions"]
assert len(set(r["sha256"] for r in runs)) == 4
assert sum(r["n"] for r in runs) == 2006
assert all(not r["missing"] and r["stop"].endswith("STOP") for r in runs)
for k, r in enumerate(runs):
    v = d["first_block"][k]["variants"]
    o = v["original"]
    assert o["max_delta_rad"] < 1e-5 and not o["fault"]
    start = d["starts"][k]
    y = start["xyz"][1]
    observed = start["diff"][1][4][1] - y
    assert abs(d["early"][k][0][3][1] - y - o["limited"][1]) < .03
    assert o["desired"][1] > 0 and observed * o["limited"][1] > 0
    print(r["time"], o["desired"][1], o["limited"][1], round(observed, 2))
    if k in (0, 3):
        assert observed > 0
        block = r["cube_open"]
        assert block["n"] == r["fresh_after_write"] == r["m4"]["open_steps"]
        assert block["span"][-1]-block["span"][0] < .08
        assert block["writes"] == 1 and block["plus5_s"] is None
        assert abs(r["before"][2] - block["current"][2]) <= .5 and block["current"][2] == -1043
        assert r["first_open"]["to50_s"] < 1.31
        assert r["m3"]["longest"] < .7 < 7 < r["m4"]["longest"]
        assert not r["m4"]["reclose"]
    else:
        assert observed < 0 < v["wrist"]["limited"][1]
        assert all(v[z]["limited"][1] < 0 for z in ("external","width","shift_up"))
        assert all(m[1] == 28 for m in d["landmarks"]["model"][k]["handle"])
attempts = [a for r in runs for a in r.get("attempts", [])]
assert len(attempts) == 4 and sum(a["shadow_closed"] for a in attempts) == 32
assert all(a["closure"]["low"] < 5.2 and a["reopen"]["to50_s"] < .62
           and a["outward"] > 22 and a["max_raise"] >= 21 for a in attempts)
assert math.dist(*(a["closure"]["at"][3] for a in attempts[1:3])) < .51
assert sum(len(r.get("attempts", [None])) - 1 for r in runs) == 2
print("Verified four sessions, two sustained release requests, four misses and two failed retries.")