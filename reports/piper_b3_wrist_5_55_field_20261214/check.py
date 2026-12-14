"""Verify all aggregate counts directly from the small per-run evidence."""
import json
import re
from pathlib import Path

data = json.loads(Path(__file__).with_name("evidence.json").read_bytes())
runs = data["runs"]
current, previous = runs[:11], runs[11:]


def indices(records):
    return [x["index"] for x in records]


assert indices(runs) == list(range(1, 16))
assert sum(e["n"] for e in current) == 2831
for name in ("log_sha", "inputs_sha", "motor_sha"):
    assert len({e[name] for e in runs}) == len(runs)
    assert all(re.fullmatch(r"[0-9a-f]{64}", e[name]) for e in runs)
for e in runs:
    assert e["stop_ack"]
    assert e["mm"] == (5 if e["index"] <= 11 else 15)
    assert e["profile"] == f"B3-Drawer-J35-Wrist-E03-{e['mm']}-20261214"
    if e["first_band_step"]:
        assert e["first_close"] < e["first_band_step"] <= e["n"]
        assert e["max_band"] >= 54
    else:
        assert e["max_band"] <= 4
    if e["stable_step"]:
        assert e["first_open"] < e["stable_step"] <= e["n"] - 5
        assert abs(e["final_mm"] - 55) < 0.1

attempts = [e for e in current if e["first_close"]]
opened = [e for e in attempts if e["first_band_step"]]
released = [e for e in opened if e["stable_step"]]
miss = [e for e in attempts if not e["first_band_step"]]
assert indices(e for e in current if not e["first_close"]) == [9]
assert len(attempts) == 10
assert indices(opened) == [2, 3, 4, 5, 6, 7, 10, 11]
assert indices(released) == [2, 5, 10, 11]
assert indices(miss) == [1, 8]
assert all(e["first_close"] and not e["first_band_step"] for e in previous)
assert indices(e for e in opened if e["first_open"] and not e["stable_step"]) == [4, 7]
assert all(e["first_open"] is None or e["first_open"] > e["first_band_step"] for e in opened)
assert indices(e for e in current if e["stop"] == "width") == [3, 6]
assert indices(e for e in opened if e["terminal_blocks_hold_only"] and not e["first_open"]) == [3, 6]
assert all(e["reversals"] == e["new_post_hold"] for e in opened)
assert sum(e["new_post_hold"] for e in opened) == 38
assert current[6]["reversals"] == 17 and current[6]["n_after_close"] == 34
assert current[6]["example_blocks"] == ["HHHHHHHR", "HHHHHHRR"]
assert current[6]["example_steps"] == [191, 192]
assert current[10]["stable_step"] < 240 < 310 < current[10]["retry"][0]
assert all(e["camera_gaps"][r][:2] == [0, 0] for e in current for r in ("wrist", "external"))
assert indices(data["anomalies"]) == [2, 3, 6]
assert [x["negative_bus"] for x in data["anomalies"]] == [0, 7, 7]
assert [current[i-1]["minimum_raw_mm"] for i in (2, 3, 6)] == [-17.059, -1.867, -1.181]
for label, group, interval in (("opened", opened, (997, 1048)), ("miss", miss, (60, 103.5)), ("reference", previous, (43, 90))):
    ma = [e["grip_window"][1] for e in group]
    assert (min(ma), max(ma)) == interval
    print(label, indices(group), "mA", interval)
print("5/55: 11 executed, 10 closed, 8 opened, 4 opened and released, 38 reclosures at new chunks")
print("15/55: 4 executed and closed, 0 opened")
