"""Check host adapter re-enumeration and recent file coverage without hardware writes."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess


BEIJING = timezone(timedelta(hours=8))
REPORT_START = datetime(2026, 12, 6, 20, 15, tzinfo=BEIJING)


def host_command(*args):
    return subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=8, check=False)


def time_at(seconds):
    return datetime.fromtimestamp(seconds, BEIJING).isoformat(timespec="milliseconds")


def interface_record():
    result = host_command("/usr/sbin/ip", "-j", "-d", "-s", "link", "show", "dev", "can0")
    if result.returncode:
        return None, None
    entry, = json.loads(result.stdout)
    dev = (Path("/sys/class/net/can0") / "device").resolve(strict=True)
    parent = next((p for p in (dev, *dev.parents) if (p / "idVendor").exists()), None)
    usb = {key: (parent / key).read_text().strip() for key in ("idVendor", "idProduct", "serial")}
    info = entry["linkinfo"]["info_data"]
    io = entry.get("stats64", entry.get("stats", {}))
    return ({"name": entry["ifname"], "index": entry["ifindex"], "usb_port": parent.name,
             "usb_device_number": int((parent / "devnum").read_text()), "up": "UP" in entry["flags"],
             "state": info.get("state"), "bitrate": info.get("bittiming", {}).get("bitrate"),
             "rx": io.get("rx", {}).get("packets"), "tx": io.get("tx", {}).get("packets")}, usb)


def scan_coverage(root):
    episodes = []
    diagnostics = []
    for project in sorted(root.glob("piper*")):
        work = project / "agilex_data_tools"
        for path in sorted((work / "recordings").glob("20261206_*")):
            alignment = path / "alignment.jsonl"
            summary = path / "episode_summary.json"
            episodes.append({"episode": path.name, "has_final_summary": summary.is_file(),
                             "alignment_modified_at": time_at(alignment.stat().st_mtime) if alignment.is_file() else None})
        for folder in (project / "diagnostics", work / "policy_runs"):
            for path in folder.glob("*"):
                mtime = path.stat().st_mtime
                if mtime >= REPORT_START.timestamp():
                    diagnostics.append({"category": folder.name, "name": path.name, "modified_at": time_at(mtime)})
    return episodes, diagnostics


def main():
    now = datetime.now(BEIJING)
    mount = host_command("findmnt", "-rn", "--source", "/dev/sdb1", "--output", "TARGET")
    root = next((Path(line) / "ZPWang" for line in mount.stdout.splitlines()
                 if (Path(line) / "ZPWang").is_dir()), None)
    if root is None:
        raise RuntimeError("ZPWang was not found on the expected mount")
    interface, usb = interface_record()
    bindings = sorted(root.glob("piper*/agilex_data_tools/can0_stop_binding.json"))
    binding = json.loads(bindings[0].read_bytes()) if bindings else None
    base = {"checked_at": now.isoformat(timespec="milliseconds"), "window_start": REPORT_START.isoformat(),
            "interface": interface, "binding": None}
    if binding and interface:
        base["binding"] = {"saved_index": binding.get("ifindex"), "current_index": interface["index"],
                           "usb_identity_matches": usb == binding.get("usb"),
                           "same_os_boot": Path("/proc/sys/kernel/random/boot_id").read_text().strip() == binding.get("boot")}
    episodes, logs = scan_coverage(root)
    base["saved_episodes"] = episodes
    base["recent_direct_diagnostics_and_policy_entries"] = logs
    log = host_command("journalctl", "-k", "--since", "2026-12-06 16:20:00", "--no-pager", "-o", "short-iso")
    port = interface["usb_port"] if interface else ""
    events = []
    for line in log.stdout.splitlines():
        if not port or not re.search(rf"(?:usb |gs_usb ){re.escape(port)}(?=[:\s])", line):
            continue
        for expression, kind in ((r"USB disconnect", "usb_disconnect"),
                                 (r"new (?:full|high|Super)\S* USB device", "usb_new_device"),
                                 (r"reset .* USB device", "usb_reset"),
                                 (r"Configuring for .* interfaces", "gs_usb_registration")):
            if re.search(expression, line, re.I):
                events.append({"at": line.split()[0], "event": kind})
                break
    base.update(kernel_exit=log.returncode, same_port_usb_events=events)
    print(json.dumps(base, ensure_ascii=True))


if __name__ == "__main__":
    main()
