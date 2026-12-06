"""Install the host-only CAN supervisor and its unprivileged passive listener."""

from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pwd
import subprocess
import sys
import tempfile


LIB = Path("/usr/local/libexec/piper-can-reconnect")
CONFIG = Path("/etc/piper-can-reconnect.json")
UNITS = Path("/etc/systemd/system")
STATE = Path("/var/lib/piper-can-reconnect")
SERVICES = ("piper-can-reconnect.service", "piper-can-listener.service")


def call(*args):
    result = subprocess.run(args, capture_output=True, text=True, timeout=10, check=False)
    if result.returncode:
        raise RuntimeError(f"{Path(args[0]).name}: {result.stderr.strip()}")
    return result.stdout


def put_new(path, data, mode=0o644):
    with path.open("xb") as output:
        os.fchmod(output.fileno(), mode)
        output.write(data.encode() if isinstance(data, str) else data)


def configuration(inputs):
    selected, = json.loads(call("/usr/bin/findmnt", "-J", "--source", "/dev/sdb1", "--output", "TARGET,UUID"))["filesystems"]
    root = Path(selected["target"]) / "ZPWang"
    old, = sorted(root.glob("piper*/agilex_data_tools/can0_stop_binding.json"))
    payload = old.read_bytes()
    if hashlib.sha256(payload).hexdigest() != inputs["expected_binding_sha256"]:
        raise RuntimeError("STOP binding changed since inventory")
    binding = json.loads(payload)
    dev = Path("/sys/class/net/can0/device").resolve(strict=True)
    if (dev / "driver").resolve(strict=True).name != "gs_usb":
        raise RuntimeError("can0 no longer uses the verified USB driver")
    usb = next(p for p in (dev, *dev.parents) if (p / "idVendor").is_file())
    current = {k: (usb / k).read_text().strip() for k in ("idVendor", "idProduct", "serial")}
    if not current["serial"] or current != binding["usb"] or not selected.get("uuid"):
        raise RuntimeError("Adapter identity or data disk no longer matches the inspected station")
    name = pwd.getpwuid(old.stat().st_uid).pw_name
    return {"operator": name, "disk_uuid": selected["uuid"], "usb": current,
            "project": old.parents[1].name}, payload


def unit_files(operator):
    supervisor = f"""[Unit]
Description=Reattach the approved PiPER USB-CAN interface
After=local-fs.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 -B -u {LIB}/service.py link
RuntimeDirectory=piper-can-reconnect
RuntimeDirectoryMode=0755
Restart=on-failure
RestartSec=2s
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=full
CapabilityBoundingSet=CAP_NET_ADMIN
RestrictAddressFamilies=AF_UNIX AF_NETLINK

[Install]
WantedBy=multi-user.target
"""
    listener = f"""[Unit]
Description=PiPER receive-only CAN listener and STOP binding refresh
After=piper-can-reconnect.service
Wants=piper-can-reconnect.service

[Service]
Type=simple
User={operator}
ExecStart=/usr/bin/python3 -B -u {LIB}/service.py listen
RuntimeDirectory=piper-can-listener
RuntimeDirectoryMode=0755
Restart=on-failure
RestartSec=2s
NoNewPrivileges=yes
PrivateTmp=yes
ProtectSystem=full
CapabilityBoundingSet=
RestrictAddressFamilies=AF_UNIX AF_NETLINK AF_CAN
Nice=5

[Install]
WantedBy=multi-user.target
"""
    return dict(zip(SERVICES, (supervisor, listener)))


def main():
    inputs = json.loads(sys.argv[1])
    config, original_binding = configuration(inputs)
    if any(p.exists() for p in (LIB, CONFIG, STATE, *(UNITS / name for name in SERVICES))):
        raise RuntimeError("A reconnect installation already exists")
    service = inputs["service"]
    passive = inputs["passive_watch"].replace(".unlink()", ".unlink(missing_ok=True)")
    compile(service, "service.py", "exec")
    compile(passive, "passive_watch.py", "exec")
    units = unit_files(config["operator"])
    with tempfile.TemporaryDirectory(prefix="piper-can-unit-check-") as tmp:
        for name, unit in units.items():
            put_new(Path(tmp) / name, unit)
        call("/usr/bin/systemd-analyze", "verify", *(str(Path(tmp) / name) for name in units))
    LIB.mkdir(mode=0o755, parents=True)
    STATE.mkdir(mode=0o700)
    put_new(LIB / "service.py", service)
    put_new(LIB / "passive_watch.py", passive)
    put_new(CONFIG, json.dumps(config) + "\n")
    put_new(STATE / "initial-stop-binding.json", original_binding, mode=0o600)
    for name, unit in units.items():
        put_new(UNITS / name, unit)
    call("/usr/bin/systemctl", "daemon-reload")
    call("/usr/bin/systemctl", "enable", "--now", *SERVICES)
    print(json.dumps({"installed_at": datetime.now().astimezone().isoformat(),
                      "services": list(SERVICES), "unit_syntax_verified": True,
                      "adapter_enrollment_verified": True,
                      "service_sha256": hashlib.sha256(service.encode()).hexdigest(),
                      "passive_sha256": hashlib.sha256(passive.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
