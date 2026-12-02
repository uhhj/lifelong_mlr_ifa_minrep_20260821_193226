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

DURATION = 180
CAN = "can0,150:C00007FF,159:C00007FF,2A1:C00007FF,2A8:C00007FF,#1FFFFFFF"


def usb_filter(address):
    return f"link[11] = {int(address)} and link[9] = 3 and (link[10] = 2 or link[10] = 130)"


def can_adapter():
    interface = Path("/sys/class/net/can0/device").resolve(strict=True)
    device = interface.parent
    if (interface / "driver").resolve(strict=True).name != "gs_usb":
        raise RuntimeError("can0 的驱动不是 gs_usb，无法核对其 USB 下行。")
    if ((device / "idVendor").read_text().strip(), (device / "idProduct").read_text().strip()) != ("1d50", "606f"):
        raise RuntimeError("can0 的 USB-CAN 型号与现场绑定不一致。")
    if sorted(p.name for p in (interface / "net").iterdir()) != ["can0"] or Path("/sys/class/net/can0/dev_port").read_text().strip() != "0":
        raise RuntimeError("无法将 can0 唯一映射到这只 USB-CAN 的通道 0。")
    endpoints = sorted(int((ep / "bEndpointAddress").read_text().strip(), 16)
                       for ep in interface.glob("ep_*") if (ep / "type").read_text().strip() == "Bulk")
    if len(endpoints) != 2 or not 0 < endpoints[0] < 128 <= endpoints[1]:
        raise RuntimeError("无法确认 can0 的 USB 批量端点。")
    return (interface.name, int((device / "busnum").read_text()), int((device / "devnum").read_text()),
            endpoints[0], endpoints[1])


def can_usb_filter(dev, send_ep, recv_ep):
    # usbmon mmapped header is 64 bytes; gs_host_frame.can_id is little-endian at offset 4.
    # Keep host writes/completions, STOP/gripper echoes or incoming frames, and the status clock reference.
    return (f"link[11] = {dev} and link[9] = 3 and (link[10] = {send_ep} or "
            f"(link[10] = {recv_ep} and link[8] = 67 and (link[68:4] = 0xa1020000 or "
            "link[68:4] = 0x50010000 or link[68:4] = 0x59010000)))")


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
    from capture import adapter
    initial = adapter()
    bridge = can_adapter()
    print(f"被动记录 Pika、can0 和 USB-CAN 下行，时长 {DURATION} 秒。", flush=True)
    subprocess.run(["sudo", "-v"], check=True)
    if adapter() != initial or can_adapter() != bridge:
        raise RuntimeError("授权期间 USB 绑定变化，请重新打开采集。")
    _, bus, dev = initial
    for number in {bus, bridge[1]}:
        if not Path(f"/dev/usbmon{number}").exists():
            raise RuntimeError(f"系统缺少 /dev/usbmon{number}。")
    folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("pair_%Y%m%d_%H%M%S_"), dir=HERE))
    print(f"保存位置 {folder}", flush=True)
    with ExitStack() as stack:
        def output(name):
            return stack.enter_context((folder / name).open("xb", buffering=0))
        events = output("timeline.txt")
        def mark(message):
            events.write(f"{time.time_ns()} {time.monotonic_ns()} {message}\n".encode())
        mark(f"start usb={initial} duration={DURATION}")
        mark(f"gs_usb={bridge}")
        can = subprocess.Popen(["/usr/bin/stdbuf", "-oL", "/usr/bin/candump", "-L", "-D", "-d", CAN],
                               stdout=output("can.log"), stderr=output("can.stderr"))
        stack.callback(stop_child, can)
        captures = {}
        for filename, stderr_name, usb_bus, rule in (
                ("pika.pcap", "usb.stderr", bus, usb_filter(dev)),
                ("can-usb.pcap", "can-usb.stderr", bridge[1], can_usb_filter(*bridge[2:]))):
            cmd = ["sudo", "-n", "/usr/bin/timeout", "--signal=INT", "--kill-after=5s", f"{DURATION}s",
                   "/usr/bin/tcpdump", "-i", f"usbmon{usb_bus}", "-s", "65535", "-U", "-w", "-", rule]
            child = subprocess.Popen(cmd, stdout=output(filename), stderr=output(stderr_name))
            captures[filename] = child
            stack.callback(stop_child, child)
        last_state = None
        ready = False
        deadline = time.monotonic() + 10
        while any(child.poll() is None for child in captures.values()):
            for name, child in captures.items():
                if child.poll() not in (None, 124):
                    raise RuntimeError(f"{name} 异常退出，退出码 {child.returncode}。")
            if can.poll() is not None:
                raise RuntimeError(f"CAN 监听提前结束，退出码 {can.returncode}。查看 can.stderr。")
            if adapter() != initial or can_adapter() != bridge:
                raise RuntimeError("USB 设备已重新枚举，本次绑定失效。")
            state = link_state()
            if state != last_state:
                mark(f"can ifindex={state[0]} state={state[1]}")
                if last_state and last_state[0] != state[0]:
                    raise RuntimeError("can0 已重新枚举，本次绑定失效。")
                last_state = state
            if not ready:
                if all((folder / name).stat().st_size >= 24 for name in captures):
                    ready = True
                    mark("both pcap headers present; CAN listener running")
                    print(f"记录已开始，can0 当前为 {state[1]}。已打开三路只读监听。", flush=True)
                elif time.monotonic() > deadline:
                    raise RuntimeError("USB 抓包未就绪。查看 usb.stderr。")
            time.sleep(.1)
        for name, child in captures.items():
            mark(f"{name} exit={child.returncode} bytes={(folder/name).stat().st_size}")
        if not ready or any(child.returncode != 124 for child in captures.values()):
            raise RuntimeError("USB 抓包未正常完成。查看 usb.stderr。")
        empty = [name for name in captures if (folder / name).stat().st_size <= 24]
        if empty:
            print("该时段没有匹配的 USB 传输：" + "、".join(empty), flush=True)
            mark("empty " + " ".join(empty))
            raise RuntimeError("记录覆盖不完整，已保存各通道已有数据。")
    print(f"记录结束。请核对该时段是否覆盖异常及实际下行指令。目录 {folder}", flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        capture_pair()
    except (OSError, RuntimeError, subprocess.CalledProcessError, StopIteration) as exc:
        raise SystemExit(str(exc))
    except KeyboardInterrupt:
        raise SystemExit("现场结束了被动记录，已写入的部分保存在本轮目录。")
