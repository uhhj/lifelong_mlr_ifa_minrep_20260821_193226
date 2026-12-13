from pathlib import Path
from statistics import median
import json, hashlib, sys

work = Path(sys.argv[1])
dest = Path(sys.argv[2])


def get(n):
    return json.loads((work / (n + ".out")).read_bytes())


m = get("metrics")
a = get("camera_swap")
v = get("temporal")
repeat = get("realrepeat")
assert a["field"] == get("sweep")["field"] and a["test"] == get("sweep")["test"]
assert [z["model"] for z in m["field"]] == ["L15", "K15", "J35", "J35", "J35"]
assert [z["n_closed"] for z in m["field"]] == [0, 0, 0, 0, 67]
assert sum(z["steps"] for z in m["field"]) == 517
assert all(z["missing_state_rows"] == 0 and z["steps"] == z["full_windows"] for z in m["field"])
last = m["field"][-1]
assert [q[0] for q in last["switches"][2::2]] == [96, 104, 112, 120, 128, 136, 144]
assert all(z[2].startswith("O") for z in last["whole_block_plans"] if z[0] <= 144)
assert last["terminal_intent"].endswith("C" * 27)
assert a["model"] == last["model_hash"]
assert max(r["max_abs_mm"] for r in a["field"]) < 0.001
assert all(z["range_over_demo_axes_mm"][-1] < 0 for z in [last])
assert [(z["i"], z["phase"], z["rank"]) for z in v] == [
    (z["index"], z["phase"], z["rank"]) for z in a["swaps"]
]


def rates(rows):
    return dict(
        n=len(rows),
        closed_out=sum(d > 5 and set(cls) <= set("CH") for d, _, cls in rows),
        hold=sum(cls == "HHHHHHHH" for _, _, cls in rows),
        median_d8_mm=round(median(d for d, _, _ in rows), 3),
        max_d8_mm=max(d for d, _, _ in rows),
        median_lateral_mm=round(median(l for _, l, _ in rows), 3),
    )


def variant(rows, cond):
    return rates(
        [
            (r["variants"][cond]["d8"][0], r["variants"][cond]["d8"][1], r["variants"][cond]["plan"])
            for r in rows
        ]
    )


f = [r for r in a["field"] if r["index"] >= 152]
assert len(f) == 5
m["widths"] = {k: variant(f, k) for k in f[0]["variants"]}
m["test_widths"] = {k: variant(a["test"], k) for k in a["test"][0]["variants"]}
m["paired"] = {}
for stage in ["hold", "pull10"]:
    hs = [r for r in a["swaps"] if r["phase"] == stage]
    ts = [r for r in v if r["phase"] == stage]
    assert len(hs) == 40 and len({r["rank"] for r in hs}) == 8
    m["paired"][stage] = {key: rates([r[key] for r in hs]) for key in ["overhead", "wrist", "both"]}
    m["paired"][stage].update(
        {key: rates([r[key] for r in ts]) for key in ["repeat_last", "repeat_first", "reverse_prefix"]}
    )
m["field_repeat"] = {
    k: rates([r[k] for r in repeat if r["i"] >= 152])
    for k in ["real_last", "real_first", "reversed_prefix"]
}
m["other_models"] = {
    k: rates([(d[0], d[1], cls) for i, d, cls in rows if i >= 152]) for k, rows in a["counter"].items()
}
m["late_blocks"] = [
    dict(index=r["index"], time=r["t"], steps_used=r["n"], **r["variants"]["original"]) for r in f
]
m["checks"] = {
    k: hashlib.sha256((work / (k + ".out")).read_bytes()).hexdigest()
    for k in ["metrics", "camera_swap", "temporal", "realrepeat"]
}
assert m["widths"]["original"]["closed_out"] == 0 and m["widths"]["14"]["closed_out"] == 0
assert (
    m["paired"]["pull10"]["wrist"]["closed_out"] == 40
    and m["paired"]["hold"]["wrist"]["closed_out"] == 17
)
assert (
    m["paired"]["pull10"]["overhead"]["closed_out"] == 1
    and m["field_repeat"]["real_last"]["closed_out"] == 0
)
(dest / "evidence.json").write_text(
    json.dumps(m, ensure_ascii=False, indent=2) + "\n", encoding="utf8", newline="\n"
)
print(
    json.dumps({k: m[k] for k in ["paired", "widths", "field_repeat", "other_models", "late_blocks"]})
)
