"""PiPER I1 and manual Pika USB transport for the 30/70 mm binary targets."""

from collections import deque
import fcntl
import os
import select
import struct
import termios
import threading
import time
import tty

if __package__:
    from .pika17_guard.boundary import CURRENT, OFF, ON, impossible_fields, motor_events, width
else:
    from pika17_guard.boundary import CURRENT, OFF, ON, impossible_fields, motor_events, width


PORT = '/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0'
CLOSE_MM = 30
OPEN_MM = 70
FEEDBACK_NS = 25_000_000
CURRENT_SETTLE_S = 0.35
ACK_S = 1.0
POSITION = {
    CLOSE_MM: struct.pack('<Bf2s', 0x17, 0.6082233786582947, b'\r\n'),
    OPEN_MM: struct.pack('<Bf2s', 0x17, 1.2174055576324463, b'\r\n'),
}


class PikaUsb17:
    def __init__(self, port=PORT):
        self.lock = threading.RLock()
        self.fd = os.open(port, os.O_RDWR | os.O_NONBLOCK | os.O_NOCTTY)
        self.original_tty = None
        try:
            fcntl.ioctl(self.fd, termios.TIOCEXCL)
            self.original_tty = termios.tcgetattr(self.fd)
            tty.setraw(self.fd, termios.TCSANOW)
            configured = termios.tcgetattr(self.fd)
            configured[4] = configured[5] = termios.B460800
            configured[2] |= termios.CLOCAL | termios.CREAD
            termios.tcsetattr(self.fd, termios.TCSANOW, configured)
        except BaseException:
            try:
                if self.original_tty is not None:
                    termios.tcsetattr(self.fd, termios.TCSANOW, self.original_tty)
            finally:
                os.close(self.fd)
            raise
        self.buffer = bytearray()
        self.feedback = deque(maxlen=256)
        self.trace = deque(maxlen=4096)
        self.previous_status = None
        self.armed = False
        self.off_ns = None
        self.fault = None
        self.enable_started = None
        self.current_written_ns = None
        self.enable_written_ns = None

    @property
    def enabled(self):
        return self.armed and self.enable_started is None and self.off_ns is None and self.fault is None

    def _send(self, packet):
        if os.write(self.fd, packet) != len(packet):
            raise OSError('Pika USB 指令未完整写入')
        stamp = time.monotonic_ns()
        self.trace.append(dict(event='usb_write', mono_ns=stamp, opcode=packet[0], packet=packet.hex()))
        return stamp

    def _receive(self):
        for _ in range(32):
            try:
                block = os.read(self.fd, 8192)
            except BlockingIOError:
                break
            if not block:
                break
            self.buffer.extend(block)
            for item in motor_events(self.buffer):
                if not isinstance(item, dict) or impossible_fields(item, self.previous_status):
                    continue
                motor, driver = item['motor'], item['motorstatus']
                try:
                    status = int(driver['Status'], 16)
                except ValueError:
                    continue
                self.previous_status = driver
                current = motor['Current']
                self.feedback.append((time.monotonic_ns(), width(motor['Position']), status, current))
                if not self.armed or self.off_ns is not None or status != 0x40:
                    continue
                if abs(current) >= 1000 or max(driver['DriverTemp'], driver['MotorTemp']) > 55:
                    self.fault = 'Pika 已因 1 A 过流或过温停止'
                    self.request_off()

    def read(self):
        with self.lock:
            self._receive()
            if self.feedback and time.monotonic_ns() - self.feedback[-1][0] <= FEEDBACK_NS:
                return self.feedback[-1]
            return None

    def _wait_status(self, statuses, after_ns=0):
        deadline = time.monotonic() + ACK_S
        while time.monotonic() < deadline:
            row = self.read()
            if row and row[0] > after_ns and row[2] in statuses:
                return row
            select.select([self.fd], [], [], .01)
        raise OSError('Pika USB 未收到新鲜状态回执')

    def start_enable(self):
        with self.lock:
            if self.fault:
                raise RuntimeError(self.fault)
            if self.enabled or self.enable_started is not None:
                return
            self.enable_started = time.monotonic()
            self.current_written_ns = None
            self.enable_written_ns = None
            self.off_ns = None
            self.armed = True

    def poll_enable(self):
        with self.lock:
            row = self.read()
            if self.fault:
                raise RuntimeError(self.fault)
            if self.enable_started is None:
                return self.enabled
            if time.monotonic() - self.enable_started >= ACK_S + CURRENT_SETTLE_S:
                self.request_off()
                raise OSError('Pika USB 未收到使能回执')
            if not row:
                return False
            stamp, _, status, _ = row
            if status == 0x40 and (self.current_written_ns is None
                                  or (self.enable_written_ns is not None and stamp > self.enable_written_ns)):
                self.enable_started = None
                return True
            if status == 0x00 and self.current_written_ns is None:
                self.current_written_ns = self._send(CURRENT)
            elif (status == 0x00 and self.enable_written_ns is None
                  and stamp - self.current_written_ns >= int(CURRENT_SETTLE_S * 1e9)):
                self.enable_written_ns = self._send(ON)
            return False

    def enable(self):
        with self.lock:
            self.start_enable()
            while not self.poll_enable():
                select.select([self.fd], [], [], .01)
            return True

    def verify_feedback(self):
        with self.lock:
            row = self.read()
            if self.fault:
                raise RuntimeError(self.fault)
            if not self.enabled or row is None or row[2] != 0x40:
                raise RuntimeError('Pika USB 缺少新鲜使能反馈')
            return row

    def move(self, width_mm):
        packet = POSITION[width_mm]
        with self.lock:
            self.verify_feedback()
            return self._send(packet)

    def drain(self, state):
        with self.lock:
            self._receive()
            last = state.widths[-1][0] if state.widths else -1
            state.widths.extend(row for row in self.feedback if row[0] > last)
            if state.active and self.enable_started is None:
                self.verify_feedback()

    def request_off(self):
        with self.lock:
            if self.off_ns is None:
                self.off_ns = self._send(OFF)
            self.enable_started = None

    def confirm_off(self):
        with self.lock:
            if self.off_ns is not None:
                self._wait_status((0x00,), self.off_ns)
            self.armed = False
            return True

    def disable(self):
        with self.lock:
            self.request_off()
            return self.confirm_off()

    def close(self):
        with self.lock:
            if self.fd is None:
                return
            fd = self.fd
            try:
                if self.armed:
                    self.disable()
            finally:
                self.fd = None
                try:
                    termios.tcsetattr(fd, termios.TCSANOW, self.original_tty)
                finally:
                    os.close(fd)
