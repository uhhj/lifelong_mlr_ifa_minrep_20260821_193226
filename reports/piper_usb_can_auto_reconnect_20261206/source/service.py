"""Restore the approved host CAN interface and reopen receive-only recording."""

import errno
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile
import time


CONFIG = Path("/etc/piper-can-reconnect.json")
LINK_STATUS = Path("/run/piper-can-reconnect/status.json")
LISTENER_STATUS = Path("/run/piper-can-listener/status.json")
NET = Path("/sys/class/net")
BOOT = Path("/proc/sys/kernel/random/boot_id")
PORT = "can0"
BITRATE = 1_000_000
GOOD_CAN_STATES = {"ERROR-ACTIVE", "ERROR-WARNING", "ERROR-PASSIVE"}
INVALID_MODES = {"LISTEN-ONLY", "LOOPBACK", "PRESUME-ACK", "ONE-SHOT"}


def now():
    return time.time_ns()


def atomic_json(path, content, mode=0o644):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temp = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as output:
            os.fchmod(output.fileno(), mode)
            json.dump(content, output)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def command(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=4).stdout


def identity(name):
    entry = NET / name
    dev = (entry / "device").resolve(strict=True)
    if (dev / "driver").resolve(strict=True).name != "gs_usb":
        return None
    usb = next((p for p in (dev, *dev.parents) if (p / "idVendor").is_file()), None)
    if usb is None:
        return None
    ids = {key: (usb / key).read_text().strip() for key in ("idVendor", "idProduct", "serial")}
    return {"port": name, "ifindex": int((entry / "ifindex").read_text()), "usb": ids,
            "boot": BOOT.read_text().strip()}


def approved_interfaces(usb):
    candidates = []
    for entry in NET.iterdir():
        try:
            current = identity(entry.name)
        except FileNotFoundError:
            continue
        if current and current["usb"] == usb:
            candidates.append(current)
    return candidates


def link(name):
    data, = json.loads(command("/usr/sbin/ip", "-j", "-d", "-s", "link", "show", "dev", name))
    return data


def compatible(data):
    info = data["linkinfo"]["info_data"]
    return (data["linkinfo"]["info_kind"] == "can" and
            info.get("bittiming_const", {}).get("name") == "gs_usb" and
            info.get("bittiming", {}).get("bitrate") == BITRATE and
            {"UP", "LOWER_UP"}.issubset(data["flags"]) and
            info.get("state") in GOOD_CAN_STATES and
            not set(info.get("ctrlmode", ())) & INVALID_MODES)


def configure(approved):
    name = approved["port"]
    if identity(name) != approved:
        raise RuntimeError("CAN interface changed before configuration")
    current = link(name)
    if current["ifindex"] != approved["ifindex"]:
        raise RuntimeError("CAN instance changed before configuration")
    if name != PORT:
        if (NET / PORT).exists() or "UP" in current["flags"]:
            raise RuntimeError("Cannot rename the approved adapter to can0 safely")
        command("/usr/sbin/ip", "link", "set", "dev", name, "name", PORT)
        approved = {**approved, "port": PORT}
    if identity(PORT) != approved:
        raise RuntimeError("CAN identity changed before setting bit timing")
    if "UP" not in current["flags"]:
        command("/usr/sbin/ip", "link", "set", "dev", PORT, "type", "can",
                "bitrate", str(BITRATE), "listen-only", "off", "restart-ms", "0")
        if identity(PORT) != approved:
            raise RuntimeError("CAN identity changed before opening the link")
        command("/usr/sbin/ip", "link", "set", "dev", PORT, "up")
    if identity(PORT) != approved or not compatible(link(PORT)):
        raise RuntimeError("Approved CAN link is not ready for normal CAN traffic")
    return approved


def manage_link(usb):
    established = None
    previous = None
    while True:
        try:
            candidates = approved_interfaces(usb)
            if len(candidates) > 1:
                raise RuntimeError("Approved USB identity matched multiple interfaces")
            if not candidates:
                established = None
                state = {"state": "disconnected"}
            else:
                candidate, = candidates
                if established != candidate:
                    established = configure(candidate)
                if identity(PORT) != established or not compatible(link(PORT)):
                    raise RuntimeError("Current CAN link is down or outside the approved profile")
                state = {"state": "ready", "binding": established}
        except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            state = {"state": "unavailable", "reason": str(error)}
        if state != previous:
            atomic_json(LINK_STATUS, {**state, "at_ns": now()})
            print(json.dumps({"state": state["state"], "ifindex": state.get("binding", {}).get("ifindex"),
                              "reason": state.get("reason")}), flush=True)
            previous = state
        time.sleep(0.65)


def archive_location(config):
    mounted = command("/usr/bin/findmnt", "-rn", "--source", f"UUID={config['disk_uuid']}", "--output", "TARGET")
    projects = [Path(path) / "ZPWang" / config["project"] for path in mounted.splitlines()]
    project, = [path for path in projects if (path / "agilex_data_tools/can0_stop_binding.json").is_file()]
    return project / "agilex_data_tools/can0_stop_binding.json", project / "diagnostics/piper_passive_autoreconnect"


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def approved_binding(config, binding):
    return (binding.get("port") == PORT and binding.get("usb") == config["usb"] and
            identity(PORT) == binding and compatible(link(PORT)))


def listen_generation(config, binding):
    import passive_watch as watch

    target, folder = archive_location(config)
    if read_json(target).get("usb") != config["usb"]:
        raise RuntimeError("Saved STOP target identifies a different adapter")
    folder.mkdir(mode=0o700, exist_ok=True)
    watch.PART_SIZE = 16 * 1024 * 1024
    watch.PARTS = 32
    ring = watch.Ring(folder)
    ring.serial = max((int(p.stem.split("-")[1]) + 1 for p in folder.glob("frames-????????.bin")
                       if p.stem.split("-")[1].isdigit()), default=0)
    try:
        with watch.subscribe(PORT) as reader:
            if not approved_binding(config, binding):
                raise RuntimeError("CAN link changed while opening the listener")
            if read_json(target) != binding:
                atomic_json(target, binding, mode=0o600)
            started = now()
            counts = {"frames": 0, "error_frames": 0, "queue_drops": 0, "host_echo": 0}
            base = {"state": "listening", "port": PORT, "bound_ifindex": binding["ifindex"], "pid": os.getpid(),
                    "started_at_ns": started, "record_layout": watch.RECORD.format,
                    "record_size": watch.RECORD.size, "archive_limit_bytes": watch.PART_SIZE * watch.PARTS,
                    "receive_only": True}
            atomic_json(folder / "ready.json", base, mode=0o600)
            atomic_json(LISTENER_STATUS, {**base, **counts, "observed_at_ns": now()})
            print(f"Receive-only listener bound to {PORT} ifindex {binding['ifindex']}", flush=True)
            deadline = time.monotonic() + 1
            while True:
                ready, _, _ = select.select([reader], [], [], 0.2)
                batch = bytearray()
                if ready:
                    for _ in range(512):
                        try:
                            raw, ancillary, flags, _ = reader.recvmsg(watch.WIRE.size, watch.ANCILLARY_SIZE)
                        except BlockingIOError:
                            break
                        except OSError as error:
                            if error.errno in (errno.ENODEV, errno.ENETDOWN, errno.ENXIO):
                                return
                            raise
                        if len(raw) != watch.WIRE.size or flags & (watch.socket.MSG_TRUNC | watch.socket.MSG_CTRUNC):
                            continue
                        packed, cid, overflow, _ = watch.decode(0, raw, ancillary, flags, time.monotonic_ns())
                        batch.extend(packed)
                        counts["frames"] += 1
                        counts["error_frames"] += bool(cid & watch.ERROR_FLAG)
                        counts["queue_drops"] = max(overflow, counts["queue_drops"])
                        counts["host_echo"] += bool(flags & watch.socket.MSG_DONTROUTE)
                if batch:
                    ring.append(batch)
                if time.monotonic() >= deadline:
                    if read_json(LINK_STATUS).get("binding") != binding or not approved_binding(config, binding):
                        return
                    ring.flush()
                    atomic_json(LISTENER_STATUS, {**base, **counts, "observed_at_ns": now()})
                    deadline = time.monotonic() + 1
    finally:
        ring.close()


def manage_listener(config):
    previous = None
    while True:
        status = read_json(LINK_STATUS)
        state = {"state": "waiting_for_can", "receive_only": True}
        if status.get("state") == "ready":
            try:
                listen_generation(config, status["binding"])
                previous = None
            except (OSError, KeyError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                state = {"state": "waiting", "reason": str(error), "receive_only": True}
        if state != previous:
            atomic_json(LISTENER_STATUS, {**state, "observed_at_ns": now()})
            print(json.dumps(state), flush=True)
            previous = state
        time.sleep(0.65)


if __name__ == "__main__":
    setup = read_json(CONFIG)
    if sys.argv[1] == "link":
        manage_link(setup["usb"])
    elif sys.argv[1] == "listen":
        manage_listener(setup)
    else:
        raise SystemExit("Expected link or listen")
