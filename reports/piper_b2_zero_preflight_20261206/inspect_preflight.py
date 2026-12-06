"""Read B2 manifest metadata and passively distinguish target and feedback frames."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import select
import socket
import struct
import subprocess
import time


CONTROL_IDS = (0x151, 0x155, 0x156, 0x157, 0x159)
SAMPLE_SECONDS = 8


def read_command(*args):
    return subprocess.run(args, capture_output=True, text=True, timeout=5, check=False)


def inspect_archive():
    mount = read_command("findmnt", "-rn", "--source", "/dev/sdb1", "--output", "TARGET")
    root = next((Path(line) / "ZPWang" for line in mount.stdout.splitlines()
                 if (Path(line) / "ZPWang").is_dir()), None)
    result = {"device": "/dev/sdb1", "zpwang_mounted": root is not None}
    if root is None:
        return result
    manifests = sorted(root.glob("piper_*/agilex_data_tools/expert_sets/B2*/manifest.json"))
    result["expert_manifests"] = []
    for path in manifests:
        raw = path.read_bytes()
        manifest = json.loads(raw)
        episodes = manifest["episodes"]
        result["expert_manifests"].append({
            "set": path.parent.name,
            "manifest_sha256": sha256(raw).hexdigest(),
            "declared_episodes": manifest.get("episode_count"),
            "listed_episodes": len(episodes),
            "available_episode_directories": sum(
                (path.parent / episode["episode_dir"]).is_dir() for episode in episodes
            ),
            "declared_actions": manifest.get("total_action_count"),
            "summed_actions": sum(episode["action_count"] for episode in episodes),
        })
    return result


def link_snapshot():
    links = json.loads(read_command("/usr/sbin/ip", "-j", "-d", "-s", "link", "show", "type", "can").stdout)
    snapshot = {}
    for link in links:
        if link["ifname"] not in ("can0", "can1"):
            continue
        info = link["linkinfo"]["info_data"]
        stats = link.get("stats64", link.get("stats", {}))
        snapshot[link["ifname"]] = {
            "up": "UP" in link["flags"],
            "state": info.get("state"),
            "bitrate": info.get("bittiming", {}).get("bitrate"),
            "controller_modes": info.get("ctrlmode", []),
            "rx": stats.get("rx", {}).get("packets"),
            "tx": stats.get("tx", {}).get("packets"),
        }
    return snapshot


def sample_buses(links):
    samples = {}
    listeners = {}
    try:
        for name, link in links.items():
            if not link["up"]:
                continue
            listener = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            try:
                listener.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_ERR_FILTER,
                                    struct.pack("=I", 0x1fffffff))
                listener.bind((name,))
            except OSError as error:
                listener.close()
                samples[name] = {"socket_error": error.errno}
                continue
            listeners[listener] = name
            samples[name] = {
                "joint_frames": Counter(), "arm_status": Counter(),
                "drive_status": {str(axis): Counter() for axis in range(1, 7)},
                "control_frames_bus_rx": dict.fromkeys(map(hex, CONTROL_IDS), 0),
                "control_frames_host_echo": dict.fromkeys(map(hex, CONTROL_IDS), 0),
                "error_frames": 0,
            }

        deadline = time.monotonic() + SAMPLE_SECONDS
        while listeners and (remaining := deadline - time.monotonic()) > 0:
            ready, _, _ = select.select(listeners, [], [], remaining)
            for listener in ready:
                raw, _, flags, _ = listener.recvmsg(16)
                frame_id, length, data = struct.unpack("=IB3x8s", raw)
                sample = samples[listeners[listener]]
                if frame_id & 0x20000000:
                    sample["error_frames"] += 1
                elif length == 8:
                    if frame_id in CONTROL_IDS:
                        counter = "control_frames_host_echo" if flags & socket.MSG_DONTROUTE else "control_frames_bus_rx"
                        sample[counter][hex(frame_id)] += 1
                    elif frame_id in (0x2a5, 0x2a6, 0x2a7):
                        sample["joint_frames"][hex(frame_id)] += 1
                    elif frame_id == 0x2a1:
                        sample["arm_status"][hex(data[1])] += 1
                    elif 0x261 <= frame_id <= 0x266:
                        sample["drive_status"][str(frame_id - 0x260)][hex(data[5])] += 1
    finally:
        for listener in listeners:
            listener.close()
    return samples


def main():
    archive = inspect_archive()
    beijing = timezone(timedelta(hours=8))
    started = datetime.now(beijing).isoformat(timespec="seconds")
    before = link_snapshot()
    samples = sample_buses(before)
    after = link_snapshot()
    print(json.dumps({"sample_started_at": started, "sample_duration_seconds": SAMPLE_SECONDS, "archive": archive,
                      "link_before": before, "samples": samples, "link_after": after}, indent=2))


if __name__ == "__main__":
    main()
