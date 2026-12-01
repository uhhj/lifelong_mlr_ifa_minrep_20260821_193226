"""Install the reviewed five-file B1 adapter under the existing recorder lock."""

from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


NEW = ("b1_coupled_approach.py", "b1_coupled_live.py", "b1_coupled_calibration.json")
REPLACE = ("b1_height_preview.py", "runner.py")
PREFIX = ".b1-coupled."


def active(live):
    runner = os.fsencode(live / "runner.py")
    count = 0
    for process in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = process.read_bytes().split(b"\0")
        except OSError:
            continue
        if runner in args and {b"guard", b"infer"}.intersection(args):
            count += 1
    return count


def desktop(live):
    matches = {}
    for path in (Path.home() / "Desktop").glob("*.desktop"):
        data = path.read_bytes()
        lines = data.decode("utf8", errors="replace").splitlines()
        if any(line.startswith("Exec=") and str(live / "desktop.py") in line for line in lines):
            label = next((line[5:] for line in lines if line.startswith("Name=")), path.stem)
            matches[label] = hashlib.sha256(data).hexdigest()
    return matches


def hashes(path, names):
    return {name: hashlib.sha256((path / name).read_bytes()).hexdigest() if (path / name).is_file() else None
            for name in names}


def install(live, sync, stage):
    if stage.resolve() != stage or stage.parent != live.parent or not stage.name.startswith(PREFIX):
        raise ValueError("Expected a staging directory next to the B1 console")
    plan = json.loads((stage / "manifest.json").read_bytes())
    before, after = plan["before"], plan["after"]
    if (set(after) != set(NEW + REPLACE) or not set(after).issubset(before)
            or any(before[name] is not None for name in NEW) or any(before[name] is None for name in REPLACE)):
        raise ValueError("Invalid B1 adapter deployment manifest")
    if any(Path(name).name != name for name in before):
        raise ValueError("Expected plain filenames")
    with (sync / "recorder.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if active(live) or not desktop(live):
            raise RuntimeError("The existing B1 console must be idle")
        if hashes(live, before) != before or hashes(stage, after) != after:
            raise RuntimeError("Stage or current B1 version differs from verification")
        backup = stage / "before"
        backup.mkdir(mode=0o700)
        for name in REPLACE:
            shutil.copy2(live / name, backup / name)
            shutil.copymode(live / name, stage / name)
        for name in NEW:
            (stage / name).chmod(0o600 if name.endswith(".json") else 0o644)
        for name in NEW + REPLACE:
            data = (stage / name).read_bytes()
            if name.endswith(".py"):
                compile(data, name, "exec")
            else:
                json.loads(data)
        moved = []
        try:
            for name in NEW + REPLACE:
                os.replace(stage / name, live / name)
                moved.append(name)
            if hashes(live, before) != before | after or active(live):
                raise RuntimeError("Install verification failed or a console worker started")
        except BaseException:
            for name in reversed(moved):
                if name in REPLACE:
                    shutil.copy2(backup / name, stage / name)
                    os.replace(stage / name, live / name)
                else:
                    os.replace(live / name, stage / name)
            if hashes(live, before) != before:
                raise RuntimeError("B1 rollback verification failed")
            raise
    return hashes(backup, REPLACE)


if __name__ == "__main__":
    work, sync, operation, names, *stage = sys.argv[1:]
    live = Path(work) / "piper_test_console_pika_b1_full_v1"
    if operation not in ("inspect", "install"):
        raise SystemExit("Expected inspect or install")
    backups = install(live, Path(sync), Path(stage[0])) if operation == "install" else None
    now = datetime.now(timezone(timedelta(hours=8)))
    print(json.dumps(dict(timestamp_beijing=now.isoformat(), workers=active(live), desktop=desktop(live),
                          hashes=hashes(live, names.split(",")), backup_hashes=backups), ensure_ascii=False))
