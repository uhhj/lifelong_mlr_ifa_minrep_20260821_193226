"""Recompute counts from the reviewed per-episode evidence. No private inputs needed."""
import hashlib
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
data = json.loads((root / "evidence.json").read_bytes())
for name, sha in data["hashes"].items():
    if name.endswith(".py"):
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, name
assert data["unchanged"] and data["n_files_checked"] == 80
runs = data["runs"]
assert [e["run"] for e in runs] == list(range(1, 12))
assert len(set(e["inputs_sha"] for e in runs)) == 11
assert sum(e["n"] for e in runs) == 2831
assert all(e["baseline_error"] == 0 and e["health_error"] is None for e in runs)
assert [e["run"] for e in runs if e["first_variant_deviation_step"]] == [2, 11]
assert all(e["close_before"] == e["close_after"] for e in runs)
assert all(e["retry_before"] == e["retry_after"] for e in runs)
assert [e["run"] for e in runs if not e["close_after"]] == [9]
assert max(e["max_tracking_deg"] for e in runs) == 3.613
opened = [e for e in runs if e["first_visible"]]
assert [e["run"] for e in opened] == [2, 3, 4, 5, 6, 7, 10, 11]
assert [e["run"] for e in opened if not e["open_before"]] == [3, 6]
assert all(e["close_after"] < e["first_visible"] < e["open_after"] < e["n"] for e in opened)
assert sum(e["reclose_before"] for e in opened) == sum(e["at_new_block"] for e in opened) == 38
assert sum(e["reclose_before"] for e in runs) == 39
assert sum(e["reclose_after"] for e in runs) == 0
assert all(e["probe_final"] and not e["probe_reclose"] for e in opened)
assert sum(e["mean_after_observed_wide"] is not None for e in opened) == 4
assert [e["run"] for e in opened if e["open_before"] is None or e["open_after"] < e["open_before"]] == [3,4,5,6,7,10]
for name in ("validation","test"):
    record = data["training"][name]
    assert len(record["offsets"]) + record["censored"] == record["episodes"]
    assert round(mean(map(abs, record["offsets"])),3) == record["mae"]
    print(name, "coverage", len(record["offsets"]), "MAE", record["mae"])
for key in ("probe_release_only","probe_final"):
    print(key, [round(mean(e[key][j] for e in opened), 3) for j in range(3)])
print("10 attempts, 8 openings, 38 -> 0 reversals in openings, 39 -> 0 overall")
print("11 archived runs reproduced. No device execution or physical outcome inferred.")
