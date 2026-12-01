"""Refresh a re-enumerated, already-online PiPER adapter's binding metadata."""

from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


SHOW_CAN = ("/usr/sbin/ip", "-j", "-d", "link", "show", "dev", "can0")


def file_only(event, args):
    if event == "subprocess.Popen" and tuple(args[1]) != SHOW_CAN:
        raise RuntimeError("Only the exact CAN link status query is allowed")
    if event in {"socket.__new__", "os.system", "os.exec", "os.posix_spawn"}:
        raise RuntimeError("Device and process actions are disabled")


def check_idle(work):
    executable = os.fsencode(work / "piper_test_console_pika_b1_full_v1/runner.py")
    for path in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            cmd = set(path.read_bytes().split(b"\0"))
        except OSError:
            continue
        if executable in cmd and cmd.intersection({b"guard", b"infer"}):
            raise RuntimeError("策略台仍有运行中的会话，请先结束该会话")


def main(work):
    sys.addaudithook(file_only)
    sys.path[:0] = [str(work), str(work.parent / "synchronized_capture")]
    from capture_replug import atomic_json
    from stop_link import BINDING, check_path, snapshot

    if BINDING != work / "can0_stop_binding.json" or BINDING.is_symlink():
        raise RuntimeError("Unexpected CAN binding location")
    tx = Path("/sys/class/net/can0/statistics/tx_packets")
    previous_tx = int(tx.read_text())
    backup = None
    with BINDING.with_name("direct_install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_idle(work)
        saved_bytes = BINDING.read_bytes()
        saved = json.loads(saved_bytes)
        current, silent = snapshot()
        if (silent or not current["usb"]["serial"] or
                current != {**saved, "ifindex": current["ifindex"]}):
            raise RuntimeError("适配器或主机身份不符，绑定没有更新")
        active, = json.loads(subprocess.check_output(SHOW_CAN, text=True, timeout=2))
        state = active["linkinfo"]["info_data"]
        if (active["ifindex"] != current["ifindex"] or state["state"] != "ERROR-ACTIVE" or
                state["bittiming"]["bitrate"] != 1_000_000):
            raise RuntimeError("can0 当前状态不符合本次绑定刷新条件")
        if saved != current:
            backup = BINDING.with_name(f"{BINDING.name}.bak-{time.time_ns()}")
            with os.fdopen(os.open(backup, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
                f.write(saved_bytes)
                f.flush()
                os.fsync(f.fileno())
            if BINDING.read_bytes() != saved_bytes or snapshot() != (current, False):
                raise RuntimeError("接口在核对期间发生变化，绑定没有更新")
            atomic_json(BINDING, current)
        try:
            preview = check_path(allow_listen_only=True)
            send_capable = check_path(allow_listen_only=False)
            if preview != current or send_capable != current:
                raise RuntimeError("Unexpected post-refresh interface")
        except BaseException:
            if backup:
                atomic_json(BINDING, saved)
            raise
        updated_bytes = BINDING.read_bytes()
    now = datetime.now(timezone(timedelta(hours=8))).isoformat()
    print(json.dumps(dict(observed_at=now, saved_ifindex=saved["ifindex"], current_ifindex=current["ifindex"],
                          same_usb=True, same_boot=True, binding_updated=saved != current,
                          backup=backup.name if backup else None, can_state=state["state"],
                          bitrate=state["bittiming"]["bitrate"], preview_can_check="passed",
                          send_capable_binding_check="passed", tx_before=previous_tx, tx_after=int(tx.read_text()),
                          old_sha256=hashlib.sha256(saved_bytes).hexdigest(),
                          new_sha256=hashlib.sha256(updated_bytes).hexdigest()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True))
