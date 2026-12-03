"""Compare the field trace to the pinned vendor position encoder without opening a device."""
import argparse
from collections import Counter
import hashlib
import json
import logging
from pathlib import Path
import struct
import sys
from types import ModuleType
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piper_b1_pika_root_cause_audit_20261202"))
from audit import packets

SDK = {
    "gripper.py": "b2c66a0d9cd049226cce92d3ef6111cec40815f022ecb1fe06e6f9adad18720f",
    "serial_comm.py": "2a516fe9eb00289a45258103d87d5aba65a835428b792575501072127b6ba3e1",
}


def compare(field, source):
    hashes = {name: hashlib.sha256((source / name).read_bytes()).hexdigest() for name in SDK}
    assert hashes == SDK
    rows = [json.loads(line) for line in (field / "pika.jsonl").read_bytes().splitlines()]
    assert rows[-1]["complete"] and rows[-1]["dropped_reads"] == 0
    goals = [r for r in rows if r["event"] == "pika_target_write_end" and r["outcome"] == "sent"]
    wall, mono = map(int, (field / "timeline.txt").read_text().split()[:2])
    transmitted = []
    operations = Counter()
    for stamp, data in packets(field / "pika.pcap"):
        if rows[0]["mono_ns"] <= stamp - wall + mono <= rows[-1]["mono_ns"] and data[8:11] == b"S\x03\x02":
            payload = data[64:]
            operations[payload[0]] += 1
            if payload[0] == 0x16:
                transmitted.append((stamp - wall + mono, payload))
    assert len(transmitted) == len(goals) == 41
    package = ModuleType("pika")
    package.__path__ = [str(source)]
    expected = []
    with patch.dict(sys.modules, {"pika": package, "serial": ModuleType("serial")}):
        from pika.gripper import Gripper
        encoder = Gripper("offline-memory")
        encoder.is_connected = True
        def collect(data):
            expected.append(bytes(data))
            return True
        encoder.serial_comm.send_data = collect
        for goal in goals:
            assert encoder.set_gripper_distance(goal["goal_mm"])
        encoder.is_connected = False
    assert expected == [p for _, p in transmitted]
    last = expected[-1]
    return dict(official_source_sha256=hashes, complete_7byte_matches=len(expected),
                opcode_counts={f"0x{k:02x}":v for k,v in sorted(operations.items())},
                last_requested_mm=goals[-1]["goal_mm"], last_submitted_hex=last.hex(" "),
                last_encoded_rad=struct.unpack_from("<f",last,1)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field", type=Path)
    parser.add_argument("sdk_source", type=Path)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    print(json.dumps(compare(args.field,args.sdk_source),indent=2))
