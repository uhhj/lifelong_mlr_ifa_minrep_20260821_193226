"""Install the verified B1 log revision without constructing any hardware interface."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import sys


FILES = ("b1_pika_trace.py", "manual_sdk.py", "b1_gripper.py", "runner.py")
LIVE_NAME = "piper_test_console_pika_b1_full_v1"
STAGE_PREFIX = ".b1-pika-full-trace."


def worker_count(live):
    runner = os.fsencode(live / "runner.py")
    count = 0
    for source in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = source.read_bytes().split(b"\0")
        except OSError:
            continue
        count += runner in args and (b"guard" in args or b"infer" in args)
    return count


def desktop_entries(live):
    entries = {}
    for path in (Path.home() / "Desktop").glob("*.desktop"):
        data = path.read_bytes()
        lines = data.decode("utf-8", errors="replace").splitlines()
        if any(line.startswith("Exec=") and str(live / "desktop.py") in line for line in lines):
            name = next((line[5:] for line in lines if line.startswith("Name=")), path.stem)
            entries[name] = hashlib.sha256(data).hexdigest()
    return entries


def hashes(directory, names):
    result = {}
    for name in names:
        path = directory / name
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return result


def install(live, sync, stage):
    if stage.resolve() != stage or stage.parent != live.parent or not stage.name.startswith(STAGE_PREFIX):
        raise ValueError("Expected a private staging directory on the console filesystem")
    manifest = json.loads((stage / "manifest.json").read_bytes())
    before, after = manifest["before"], manifest["after"]
    if (set(after) != set(FILES) or not set(after).issubset(before) or before[FILES[0]] is not None
            or any(before[name] is None for name in FILES[1:]) or any(Path(name).name != name for name in before)):
        raise ValueError("Invalid deployment manifest")
    with (sync / "recorder.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if worker_count(live) or not desktop_entries(live):
            raise RuntimeError("Expected an idle existing B1 console")
        if hashes(live, before) != before or hashes(stage, after) != after:
            raise ValueError("Deployment source or baseline hash mismatch")
        backup = stage / "before"
        backup.mkdir(mode=0o700)
        for name in FILES:
            incoming = stage / name
            compile(incoming.read_bytes(), name, "exec")
            if name != FILES[0]:
                shutil.copy2(live / name, backup / name)
                shutil.copymode(live / name, incoming)
            else:
                incoming.chmod(0o644)
        replaced = []
        try:
            for name in FILES:
                os.replace(stage / name, live / name)
                replaced.append(name)
            if hashes(live, before) != before | after or worker_count(live):
                raise RuntimeError("Installed hash mismatch or concurrent console startup")
        except BaseException:
            for name in reversed(replaced):
                if name == FILES[0]:
                    os.replace(live / name, stage / name)
                else:
                    shutil.copy2(backup / name, stage / name)
                    os.replace(stage / name, live / name)
            if hashes(live, before) != before:
                raise RuntimeError("Unable to verify rollback")
            raise
    return hashes(backup, FILES[1:])


if __name__ == "__main__":
    work, sync, operation, csv_names, *stage = sys.argv[1:]
    live = Path(work) / LIVE_NAME
    if operation not in ("inspect", "install"):
        raise SystemExit("Expected inspect or install")
    backup_hashes = install(live, Path(sync), Path(stage[0])) if operation == "install" else None
    now = datetime.now(timezone(timedelta(hours=8)))
    print(json.dumps(dict(at_beijing=now.isoformat(), worker_count=worker_count(live),
                          desktop=desktop_entries(live), hashes=hashes(live, csv_names.split(",")),
                          backup_hashes=backup_hashes), ensure_ascii=False, indent=2))
