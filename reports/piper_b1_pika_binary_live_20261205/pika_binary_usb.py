"""Live USB position mode for the two openings validated on this Pika fixture."""
from collections import deque
import fcntl
import json
import os
import select
import termios
import threading
import time

from binary17 import CLOSE_MM, OPEN_MM, MIN_INTERVAL_NS
from pika17_guard.boundary import Boundary, CURRENT, OFF, ON, motor_events, width as position_mm
from pika17_guard.confirm_off import ConfirmOff


PORT = "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0"
# Byte-for-byte matches to the position requests in all five loaded bench cycles.
POSITION = {CLOSE_MM: bytes.fromhex("17bbe0483f0d0a"),
            OPEN_MM: bytes.fromhex("17df31943f0d0a")}
FRESH_NS = 25_000_000
START_STILL_NS = 105_000_000


class PikaBinaryUSB:
    def __init__(self):
        self.fd = os.open(PORT, os.O_RDWR | os.O_NONBLOCK | os.O_NOCTTY)
        try:
            tty = termios.tcgetattr(self.fd)
            if tty[4] != termios.B460800 or tty[3] & (termios.ICANON | termios.ECHO):
                raise ValueError("Pika USB 串口配置与 0x17 台架不一致")
            fcntl.ioctl(self.fd, termios.TIOCEXCL)
        except BaseException:
            os.close(self.fd)
            raise
        self.condition = threading.Condition()
        self.ended = threading.Event()
        self.feedback = deque(maxlen=4096)
        self.trace = deque(maxlen=12000)
        self.error = None
        self.boundary = Boundary(self._write, self._event)
        self.owned = False
        self.start_width = None
        self.enable_written_ns = None
        self.ready_after_ns = 0
        self.last_position_ns = None
        self.last_goal = None
        self.last_written = None
        self.off_requested = None
        self.off_check = None
        self.off_confirmed = False
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _event(self, event, **fields):
        self.trace.append(dict(event=event, mono_ns=time.monotonic_ns(), **fields))

    def _write(self, packet):
        before = time.monotonic_ns()
        if os.write(self.fd, packet) != len(packet):
            raise OSError("Pika USB 指令写入不完整")
        written = time.monotonic_ns()
        self.last_written = packet, written
        self._event("usb_write", started_ns=before, written_ns=written, packet=packet.hex())

    def _read(self):
        buf = bytearray()
        try:
            while not self.ended.is_set():
                readable = select.select([self.fd], [], [], .003)[0]
                if readable:
                    try:
                        new = os.read(self.fd, 8192)
                    except BlockingIOError:
                        continue
                    if not new:
                        raise OSError("Pika USB 反馈链路中断")
                    buf.extend(new)
                with self.condition:
                    self.boundary.tick()
                    for item in motor_events(buf):
                        self._accept(item, time.monotonic_ns())
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                if self.boundary.enabled:
                    try:
                        self.boundary.stop("Pika USB receive failed")
                    except OSError as stop_error:
                        self._event("usb_off_error", detail=str(stop_error))
                self.condition.notify_all()

    def _accept(self, item, now):
        if not self.boundary.accept(item):
            if self.off_check is not None:
                self.off_check.sample(now / 1e9, None, None, False)
            return
        motor, status = item["motor"], item["motorstatus"]
        code = int(status["Status"], 16)
        mm, speed, current = self.boundary.mm, motor["Speed"], motor["Current"]
        hot = max(status["DriverTemp"], status["MotorTemp"]) > 55
        valid = self.boundary.ready and not hot
        self._event("feedback", sample_ns=now, width_mm=mm, status=code, speed_rad_s=speed,
                    current_ma=current, motor=motor, driver=status)
        if self.boundary.enabled:
            if hot or (code == 0x40 and abs(current) >= 1000):
                self.boundary.stop("Pika overtemperature or 1 A current trip")
            elif self.last_goal is None and code == 0x40:
                if abs(mm - self.start_width) > .65 or abs(speed) > .1:
                    self.boundary.stop("Pika moved during enable")
            elif self.last_goal is not None and now - self.last_position_ns >= 4_000_000_000:
                if abs(mm - self.last_goal) > 1. or abs(speed) >= .1:
                    self.boundary.stop("Pika did not settle within 4 s")
        if valid:
            self.feedback.append((now, mm, code, current, speed))
        if self.off_check is not None:
            decision = self.off_check.sample(now / 1e9, status["Status"], speed, valid)
            if decision == "off":
                self.boundary.command(OFF)
            self.off_confirmed = decision == "confirmed"

    def _check(self):
        if self.error is not None:
            raise OSError(f"Pika USB 读取失败：{self.error}")
        if self.boundary.fault is not None:
            raise RuntimeError(f"Pika 0x17 保护：{self.boundary.fault}")

    def _publish(self, state):
        last = state.widths[-1][0] if state.widths else -1
        state.widths.extend(row[:4] for row in self.feedback if row[0] > last)

    def drain(self, state):
        with self.condition:
            self._check()
            self._publish(state)

    def switch(self, enable):
        if not enable:
            self.request_off()
            self.confirm_off()
            return
        with self.condition:
            self._check()
            now = time.monotonic_ns()
            recent = [row for row in self.feedback if now - row[0] <= 250_000_000]
            if self.owned or self.boundary.bad_since is not None or not recent:
                raise ValueError("Pika 未取得连续失能反馈")
            if (now - recent[-1][0] >= FRESH_NS or recent[-1][0] - recent[0][0] < START_STILL_NS
                    or any(code != 0 or abs(mm - OPEN_MM) > .65 or abs(speed) > .1
                           for _, mm, code, _, speed in recent)):
                raise ValueError("Pika 起始需在 66 mm 附近、静止且失能")
            self.start_width = recent[-1][1]
            self.owned = True
            self.boundary.command(CURRENT)
            self.boundary.command(ON)
            if self.last_written is None or self.last_written[0] != ON:
                raise OSError("Pika 使能未写入")
            self.enable_written_ns = self.last_written[1]
            deadline = time.monotonic() + .35
            while time.monotonic() < deadline:
                self._check()
                row = self.feedback[-1]
                if row[0] > self.enable_written_ns and row[2] == 0x40:
                    self.ready_after_ns = row[0] + START_STILL_NS
                    return
                self.condition.wait(.005)
            raise OSError("Pika 未确认使能")

    def verify_feedback(self, state=None, *, deadline_ns=None):
        with self.condition:
            now = time.monotonic_ns()
            until = min(now + FRESH_NS, deadline_ns) if deadline_ns is not None else now + FRESH_NS
            while self.boundary.bad_since is not None:
                self._check()
                remaining = until - time.monotonic_ns()
                if remaining <= 0:
                    raise RuntimeError("Pika 反馈复核超时")
                self.condition.wait(remaining / 1e9)
            self._check()
            if not self.owned or not self.feedback:
                raise RuntimeError("Pika 尚未确认使能")
            sample = self.feedback[-1]
            now = time.monotonic_ns()
            if (sample[2] != 0x40 or now - sample[0] >= FRESH_NS or now >= until):
                raise RuntimeError("Pika 缺少新鲜使能反馈或预测已过期")
            if state is not None:
                self._publish(state)
            return sample

    def command_once(self, goal, *, deadline_ns):
        with self.condition:
            _, measured, _, _, speed = self.verify_feedback(deadline_ns=deadline_ns)
            now = time.monotonic_ns()
            if self.last_position_ns is not None:
                if (now - self.last_position_ns < MIN_INTERVAL_NS
                        or abs(measured - self.last_goal) > 1. or abs(speed) >= .1):
                    return None
            expected = OPEN_MM if self.last_goal == CLOSE_MM else CLOSE_MM
            if goal != expected or now < self.ready_after_ns:
                raise ValueError("Pika 二值指令顺序或使能状态异常")
            self.last_written = None
            self.boundary.command(POSITION[goal])
            self._check()
            if self.last_written is None or self.last_written[0] != POSITION[goal]:
                raise OSError("Pika 0x17 位置指令未写入")
            self.last_goal = goal
            self.last_position_ns = self.last_written[1]
            return self.last_position_ns

    def request_off(self):
        with self.condition:
            if not self.owned or self.off_requested is not None:
                return
            self.boundary.command(OFF)
            self.off_requested = time.monotonic()
            self.off_check = ConfirmOff(self.off_requested)

    def confirm_off(self):
        with self.condition:
            if not self.owned:
                return
            if self.off_requested is None:
                raise RuntimeError("Pika 失能请求未发送")
            while not self.off_confirmed and self.error is None:
                left = self.off_requested + 2.0 - time.monotonic()
                if left <= 0:
                    break
                self.condition.wait(left)
            if not self.off_confirmed:
                raise RuntimeError("Pika 未确认持续失能")
            self.owned = False

    def save_trace(self, path):
        with self.condition:
            rows = list(self.trace)
        with path.open("x", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def close(self):
        try:
            if self.owned:
                self.request_off()
                self.confirm_off()
        finally:
            self.ended.set()
            self.reader.join()
            os.close(self.fd)
