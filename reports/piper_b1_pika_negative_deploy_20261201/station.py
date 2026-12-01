"""Inspect or install the verified B1 Pika revision without running the console."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shutil
import sys


CHANGED = ("manual_sdk.py", "b1_gripper.py", "runner.py")
CONSOLE = "piper_test_console_pika_b1_full_v1"
BEIJING = timezone(timedelta(hours=8))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def active_workers(live):
    runner = os.fsencode(live / "runner.py")
    workers = Counter()
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = path.read_bytes().split(b"\0")
        except OSError:
            continue
        if runner in args:
            workers.update(mode.decode() for mode in (b"guard", b"infer") if mode in args)
    return dict(workers)


def desktop_entries(live):
    entries = {}
    for path in sorted((Path.home() / "Desktop").glob("*.desktop")):
        data = path.read_bytes()
        lines = data.decode("utf-8", errors="replace").splitlines()
        command = next((line[5:] for line in lines if line.startswith("Exec=")), "")
        if str(live / "desktop.py") in command:
            name = next((line[5:] for line in lines if line.startswith("Name=")), path.stem)
            entries[name] = hashlib.sha256(data).hexdigest()
    return entries


def height_log(work):
    folder = work / "policy_runs"
    candidates = sorted(folder.glob("*_B1*.jsonl"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in candidates:
        with path.open("rb") as handle:
            header = json.loads(handle.readline())
        if header.get("b1_relative_height_preview_only"):
            break
    else:
        return None

    data = path.read_bytes()
    events = Counter()
    opening = []
    commands = 0
    terminations = []
    for line in data.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        row = json.loads(line)
        event = row["event"]
        events[event] += 1
        if (row.get("mode") == "execute" or row.get("sent") is not None
                or row.get("pika_target_mm") is not None or event in ("start", "send_interrupted")):
            commands += 1
        if event == "prediction" and row.get("q"):
            opening.append(row["q"][6])
        if event == "end":
            terminations.append(row.get("outcome"))

    return dict(start_beijing=datetime.fromtimestamp(header["wall_ns"] / 1e9, BEIJING).isoformat(),
                sha256=hashlib.sha256(data).hexdigest(), events=dict(events), actual_target_rows=commands,
                opening_samples=len(opening), nonpositive_opening=sum(width <= 0 for width in opening),
                opening_mm=[round(min(opening), 3), round(max(opening), 3)] if opening else None,
                terminations=terminations)


def verify_hashes(directory, expected):
    for name, digest in expected.items():
        if sha(directory / name) != digest:
            raise ValueError(f"Unexpected SHA-256 for {name}")


def install(work, live, sync, stage):
    if (stage.parent != work or not stage.name.startswith(".b1-pika-review.")
            or stage.resolve() != stage):
        raise ValueError("Invalid same-filesystem staging path")
    manifest = json.loads((stage / "manifest.json").read_bytes())
    before, after = manifest["before"], manifest["after"]
    if set(after) != set(CHANGED) or not set(after).issubset(before):
        raise ValueError("Invalid replacement manifest")
    backup = stage / "before"
    if not desktop_entries(live):
        raise RuntimeError("No desktop shortcut targets the verified console")
    with (sync / "recorder.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if active_workers(live):
            raise RuntimeError("PiPER console worker is running")
        verify_hashes(live, before)
        verify_hashes(stage, after)
        backup.mkdir(mode=0o700)
        for name in CHANGED:
            incoming = stage / name
            compile(incoming.read_bytes(), name, "exec")
            shutil.copy2(live / name, backup / name)
            shutil.copymode(live / name, incoming)
        replaced = []
        try:
            for name in CHANGED:
                os.replace(stage / name, live / name)
                replaced.append(name)
            verify_hashes(live, before | after)
            if active_workers(live):
                raise RuntimeError("PiPER console worker appeared during installation")
        except BaseException:
            for name in reversed(replaced):
                shutil.copy2(backup / name, stage / name)
                os.replace(stage / name, live / name)
            verify_hashes(live, before)
            raise
    return dict(backup_dir=backup.name, backup_sha256={name: sha(backup / name) for name in CHANGED})


def main(work, sync, action, names, stage=None):
    live = work / CONSOLE
    installed = install(work, live, sync, stage) if action == "install" else None
    return dict(observed_beijing=datetime.now(BEIJING).isoformat(), workers=active_workers(live),
                hashes={name: sha(live / name) for name in names}, desktop=desktop_entries(live),
                last_height_preview=height_log(work), installation=installed)


if __name__ == "__main__":
    work_path, sync_path, operation, filenames, *stage_arg = sys.argv[1:]
    if operation not in ("inspect", "install"):
        raise SystemExit("Expected inspect or install")
    result = main(Path(work_path), Path(sync_path), operation, filenames.split(","),
                  Path(stage_arg[0]) if stage_arg else None)
    print(json.dumps(result, ensure_ascii=False, indent=2))
