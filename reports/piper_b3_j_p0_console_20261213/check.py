"""Recompute aggregate deployment checks without devices or training artifacts."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
e = json.loads((root / "evidence.json").read_bytes())
for name, h in e["code"].items():
    src = (root / "code" / name).read_bytes().replace(b"\r\n",b"\n")
    compile(src, name, "exec")
    assert hashlib.sha256(src).hexdigest() == h, name
s, v, r = e["setup"], e["offline"], e["live"]
assert e["installed"]["unchanged"] == 14 and e["installed"]["total"] == 15
assert s["sha256"] == v["sha256"] and s["key"] == v["profile"] == r["profile"] == e["ui"]["selected"]
assert e["ui"]["mode"] == "idle" and e["ui"]["shown"]
assert e["installed"]["runner_unchanged"] and s["runner"] == v["runner_sha256"]
assert s["adapter"] == v["predictor_sha256"] == e["code"]["b3_state5_policy.py"]
assert len(v["windows"]) == 8 and sum(x["windows"] for x in v["windows"]) == 1478
n = sum(x["action_blocks"] for x in v["windows"])
assert n == 192 and (n + v["field"][0]["blocks"])*8 == sum(v["classes"]) == 1728
assert v["class_mismatches"] == v["width_mismatches"] == 0
assert v["field"][0]["steps"] == 185 and v["field"][0]["closed_tail"] == 93
assert v["intent_target_mm"] == [70,30,30,70] and e["mock"]["mock_switches"] == [70,30,70]
assert v["session_reset"] and v["skipped_step"] and v["gap_reset"]
assert r["transport"]["opcode"] == "0x17"
assert r["prior_checked"] == r["verified_windows"] == r["full_predictions"] == 355
assert r["max_past_steps"] == r["replans"] == 48 and r["closed_as_preview"]
assert r["tx"] == r["usb_position_writes"] == r["exec_events"] == r["missing_state_windows"] == 0
assert r["last_status_code"] == "0001010001000000"
print("OK: source hashes, catalog, model, 1728 predicted steps, 355 live read-only windows, no writes.")
