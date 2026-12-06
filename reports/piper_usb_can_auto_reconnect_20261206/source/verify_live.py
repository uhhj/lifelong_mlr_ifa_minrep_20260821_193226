"""Read-only verification of the deployed link, STOP checks, and live listener."""

from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import time


LIB = Path("/usr/local/libexec/piper-can-reconnect")
sys.path.insert(0, str(LIB))
import service


def inspect_unit(name):
    return dict(line.split("=", 1) for line in service.command("/usr/bin/systemctl", "show", name, "-p",
        "ActiveState,SubState,MainPID,UnitFileState,NRestarts").splitlines())


def counters(link):
    values = link.get("stats64", link.get("stats", {}))
    return {way: values[way]["packets"] for way in ("rx", "tx")}


def sample():
    drive = {str(i): Counter() for i in range(1, 7)}
    counts = Counter()
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as receiver:
        receiver.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_ERR_FILTER, struct.pack("=I", 0x1fffffff))
        receiver.bind(("can0",))
        receiver.settimeout(0.2)
        end = time.monotonic() + 4
        while time.monotonic() < end:
            try:
                raw = receiver.recv(16)
            except socket.timeout:
                continue
            cid, length, data = struct.unpack("=IB3x8s", raw)
            if cid & 0x20000000:
                counts["can_errors"] += 1
            elif length == 8:
                if 0x261 <= cid <= 0x266:
                    drive[str(cid - 0x260)][f"{data[5]:#04x}"] += 1
                if cid in (0x2A5, 0x2A6, 0x2A7):
                    counts[f"{cid:#x}"] += 1
    return {"joint_feedback": {f"{i:#x}": counts[f"{i:#x}"] for i in (0x2A5, 0x2A6, 0x2A7)},
            "drive_status": drive, "can_errors": counts["can_errors"]}


def main():
    config = service.read_json(service.CONFIG)
    target, folder = service.archive_location(config)
    sys.path.insert(0, str(target.parent))
    sys.path.insert(0, str(target.parents[1] / "synchronized_capture"))
    import stop_link
    from direct_can import check_capture_link

    a, b = (inspect_unit(name) for name in ("piper-can-reconnect.service", "piper-can-listener.service"))
    before = service.link("can0")
    bound = stop_link.check_path(allow_listen_only=False)
    check_capture_link("can0")
    listen_before = service.read_json(service.LISTENER_STATUS)
    data = sample()
    listen_after = service.read_json(service.LISTENER_STATUS)
    after = service.link("can0")
    io_before, io_after = map(counters, (before, after))
    assert all(s["ActiveState"] == "active" and s["UnitFileState"] == "enabled" for s in (a, b))
    assert before["ifindex"] == after["ifindex"] == bound["ifindex"]
    assert service.identity("can0") == bound == service.read_json(target)
    assert listen_before["state"] == listen_after["state"] == "listening"
    assert int(b["MainPID"]) == listen_before["pid"] == listen_after["pid"]
    assert (listen_after["bound_ifindex"] == bound["ifindex"] and listen_after["receive_only"] and
            listen_after["observed_at_ns"] > listen_before["observed_at_ns"])
    assert service.compatible(before) and service.compatible(after)
    ready = service.read_json(folder / "ready.json")
    assert ready["bound_ifindex"] == bound["ifindex"] and ready["pid"] == listen_after["pid"]
    assert io_before["tx"] == io_after["tx"] == 0
    result = {"verified_at": datetime.now().astimezone().isoformat(timespec="seconds"),
              "units": {"reconnect": a, "listener": b}, "ifindex": bound["ifindex"], "bitrate": service.BITRATE,
              "link_state": after["linkinfo"]["info_data"]["state"], "rx_before": io_before["rx"],
              "rx_after": io_after["rx"], "tx_before": io_before["tx"], "tx_after": io_after["tx"],
              "stop_path_check": True, "capture_path_check": True,
              "listener_frames_before": listen_before["frames"], "listener_frames_after": listen_after["frames"],
              "listener_queue_drops": listen_after["queue_drops"], "listener_host_echo": listen_after["host_echo"],
              "record_archive": folder.name, "archive_limit_bytes": ready["archive_limit_bytes"],
              "independent_passive_sample": data, "service_sha256": hashlib.sha256((LIB / "service.py").read_bytes()).hexdigest(),
              "stop_link_sha256": hashlib.sha256((target.parent / "stop_link.py").read_bytes()).hexdigest(),
              "stop_panel_sha256": hashlib.sha256((target.parent / "stop_panel.py").read_bytes()).hexdigest()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
