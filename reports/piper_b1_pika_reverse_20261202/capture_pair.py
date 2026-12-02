#!/usr/bin/python3
"""Passively record the bound Pika USB adapter and gripper-related can0 traffic."""
from contextlib import ExitStack
from datetime import datetime
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

# A symlink in the user's bin directory points to the existing diagnostics directory.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from capture import adapter

DURATION = 180
CAN = "can0,150:C00007FF,159:C00007FF,2A1:C00007FF,2A8:C00007FF,#1FFFFFFF"


def usb_filter(address):
    return f"link[11] = {int(address)} and link[9] = 3 and (link[10] = 2 or link[10] = 130)"


def link_state():
    device = Path("/sys/class/net/can0")
    try:
        return (device / "ifindex").read_text().strip(), (device / "operstate").read_text().strip()
    except FileNotFoundError:
        return "missing", "missing"


def stop_child(child):
    if child.poll() is None:
        child.send_signal(signal.SIGINT)
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.terminate()


def capture_pair():
    initial = adapter()
    print("被动记录 Pika USB 与 can0，时长 3 分钟。请在本机终端完成系统授权。", flush=True)
    subprocess.run(["sudo", "-v"], check=True)
    if adapter() != initial:
        raise RuntimeError("授权期间 USB 绑定变化，请重新打开采集。")
    _, bus, dev = initial
    if not Path(f"/dev/usbmon{bus}").exists():
        raise RuntimeError(f"系统缺少 /dev/usbmon{bus}，请先检查 usbmon 是否已加载。")
    folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("pair_%Y%m%d_%H%M%S_"), dir=HERE))
    print(f"保存位置 {folder}", flush=True)
    usb_cmd = ["sudo", "-n", "/usr/bin/timeout", "--signal=INT", "--kill-after=5s", f"{DURATION}s",
               "/usr/bin/tcpdump", "-i", f"usbmon{bus}", "-s", "65535", "-U", "-w", "-", usb_filter(dev)]
    with ExitStack() as stack:
        def output(name):
            return stack.enter_context((folder / name).open("xb", buffering=0))
        events = output("timeline.txt")
        def mark(message):
            events.write(f"{time.time_ns()} {time.monotonic_ns()} {message}\n".encode())
        mark(f"start usb={initial} duration={DURATION}")
        can = subprocess.Popen(["/usr/bin/stdbuf", "-oL", "/usr/bin/candump", "-L", "-D", "-d", CAN],
                               stdout=output("can.log"), stderr=output("can.stderr"))
        stack.callback(stop_child, can)
        usb = subprocess.Popen(usb_cmd, stdout=output("pika.pcap"), stderr=output("usb.stderr"))
        stack.callback(stop_child, usb)
        last_state = None
        ready = False
        deadline = time.monotonic() + 10
        while usb.poll() is None:
            if can.poll() is not None:
                raise RuntimeError(f"CAN 监听提前结束，退出码 {can.returncode}。查看 can.stderr。")
            if adapter() != initial:
                raise RuntimeError("Pika USB 已重新枚举，本次绑定失效。")
            state = link_state()
            if state != last_state:
                mark(f"can ifindex={state[0]} state={state[1]}")
                if last_state and last_state[0] != state[0]:
                    raise RuntimeError("can0 已重新枚举，本次绑定失效。")
                last_state = state
            if not ready:
                if (folder / "pika.pcap").stat().st_size >= 24:
                    ready = True
                    mark("usb pcap header present; CAN listener running")
                    print(f"记录已开始，can0 当前为 {state[1]}。两路监听均只接收。", flush=True)
                elif time.monotonic() > deadline:
                    raise RuntimeError("USB 抓包未就绪。查看 usb.stderr。")
            time.sleep(.1)
        mark(f"usb exit={usb.returncode}")
        if not ready or usb.returncode not in (0, 124):
            raise RuntimeError("USB 抓包未正常完成。查看 usb.stderr。")
        if (folder / "pika.pcap").stat().st_size <= 24:
            raise RuntimeError("只有文件头，时段内没有匹配的 USB 传输。")
    print(f"记录结束。请核对该时段是否覆盖异常及实际下行指令。目录 {folder}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        capture_pair()
    except (OSError, RuntimeError, subprocess.CalledProcessError, StopIteration) as exc:
        raise SystemExit(str(exc))
    except KeyboardInterrupt:
        raise SystemExit("现场结束了被动记录，已写入的部分保存在本轮目录。")
