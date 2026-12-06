"""Read recently saved PiPER diagnostic coverage and sample current can0 feedback."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import socket
import struct
import subprocess
import time


ZONE = timezone(timedelta(hours=8))
WINDOW_START = datetime(2026, 12, 6, 20, 15, tzinfo=ZONE)
BINARY = struct.Struct("<QQIBBH8s")


def stamp(seconds):
    return datetime.fromtimestamp(seconds, ZONE).isoformat(timespec="milliseconds")


def read_cmd(*args):
    return subprocess.run(args, capture_output=True, timeout=6, text=True, errors="replace", check=False)


def binary_coverage(folder):
    paths = sorted(folder.glob("frames-*.bin"))
    if not paths:
        return None
    with paths[0].open("rb") as first, paths[-1].open("rb") as last:
        beginning = first.read(BINARY.size)
        complete = paths[-1].stat().st_size // BINARY.size
        if len(beginning) < BINARY.size or not complete:
            return None
        last.seek((complete - 1) * BINARY.size)
        return [stamp(BINARY.unpack(beginning)[0] / 1e9), stamp(BINARY.unpack(last.read(BINARY.size))[0] / 1e9)]


def can_sample():
    link = read_cmd("/usr/sbin/ip", "-j", "-d", "-s", "link", "show", "dev", "can0")
    if link.returncode:
        return {"interface_found": False}
    first, = json.loads(link.stdout)
    info = first["linkinfo"]["info_data"]
    counters = first.get("stats64", first.get("stats", {}))
    result = {"interface_found": True, "up": "UP" in first["flags"], "state": info.get("state"),
              "tx_before": counters.get("tx", {}).get("packets")}
    if not result["up"]:
        return result
    sample = Counter()
    axes = {f"J{i}": Counter() for i in range(1, 7)}
    error = 0
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as listener:
        listener.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_ERR_FILTER, struct.pack("=I", 0x1fffffff))
        listener.bind(("can0",))
        listener.settimeout(.2)
        deadline = time.monotonic() + 3
        result["sample_started_at"] = stamp(time.time())
        while time.monotonic() < deadline:
            try:
                raw, _, flags, _ = listener.recvmsg(16)
            except socket.timeout:
                continue
            cid, count, payload = struct.unpack("=IB3x8s", raw)
            if cid & 0x20000000:
                error += 1
                continue
            source = "host" if flags & socket.MSG_DONTROUTE else "bus"
            if cid in (0x151, 0x155, 0x156, 0x157, 0x159, 0x2a5, 0x2a6, 0x2a7):
                sample[f"{source}/{cid:#x}"] += 1
            if count == 8 and 0x261 <= cid <= 0x266:
                axes[f"J{cid - 0x260}"][f"{payload[5]:#04x}"] += 1
    tx = Path("/sys/class/net/can0/statistics/tx_packets")
    result.update(frames=sample, drive_status=axes, errors=error,
                  tx_after=int(tx.read_text()) if tx.is_file() else None)
    return result


def read_inventory():
    mount = read_cmd("findmnt", "-rn", "--source", "/dev/sdb1", "--output", "TARGET")
    root = next((Path(line) / "ZPWang" for line in mount.stdout.splitlines()
                 if (Path(line) / "ZPWang").is_dir()), None)
    result = {"at": stamp(time.time()), "window_start": WINDOW_START.isoformat(), "archives": [], "episodes": []}
    if root:
        for project in sorted(root.glob("piper*")):
            diag = project / "diagnostics"
            for folder in sorted(diag.glob("piper_passive_*"), reverse=True)[:8]:
                coverage = binary_coverage(folder)
                result["archives"].append({"folder": folder.name, "first_last_frame": coverage})
            work = project / "agilex_data_tools"
            for folder in sorted((work / "recordings").glob("20261206_*"), reverse=True)[:15]:
                summary = folder / "episode_summary.json"
                alignment = folder / "alignment.jsonl"
                if not summary.exists() or not alignment.exists():
                    continue
                meta = json.loads(summary.read_bytes())
                result["episodes"].append({"episode": folder.name, "task": meta.get("task"),
                                           "outcome": meta.get("outcome"), "pairs": meta.get("pairs"),
                                           "action_source": meta.get("action_source"),
                                           "saved_at": stamp(summary.stat().st_mtime)})
            for folder, name in ((diag, "diagnostics"), (work / "policy_runs", "policy_runs")):
                latest = sorted((p for p in folder.glob("*") if not p.name.startswith(".")),
                                key=lambda p: p.stat().st_mtime, reverse=True)[:8]
                result.setdefault("archive_inventory", []).extend({"group": name, "name": p.name,
                    "modified_at": stamp(p.stat().st_mtime), "directory": p.is_dir()} for p in latest)
    journal = read_cmd("journalctl", "-k", "--since", WINDOW_START.strftime("%Y-%m-%d %H:%M:%S"),
                       "--no-pager", "-o", "short-iso")
    relevant = [line for line in journal.stdout.splitlines() if re.search(r"gs_usb|\bcan[0-9]\b|USB disconnect|uvcvideo", line, re.I)]
    result.update(kernel_matches=relevant[-30:], kernel_exit=journal.returncode, current=can_sample())
    return result


if __name__ == "__main__":
    print(json.dumps(read_inventory(), ensure_ascii=True))
