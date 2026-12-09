"""Nonblocking, per-frame timing records for the station's two RealSense RGB streams."""
import ctypes as C
import errno
import json
import math
import sys
from pathlib import Path
from queue import Empty, Full, Queue
import struct
from threading import Event, Thread
import time


def metadata_node(video):
    root = Path("/sys/class/video4linux")
    rgb = root / Path(video).name
    index = int((rgb / "index").read_text())
    for node in root.glob("video*"):
        if ((node / "device").resolve() == (rgb / "device").resolve()
                and int((node / "index").read_text()) == index + 1):
            return "/dev/" + node.name
    raise OSError("no metadata sibling for this video interface")


def decode(payload, fmt):
    """D4XX bulk transfers contain one UVC header per frame; device values wrap at 2^32."""
    result = {
        "device_frame_counter": None, "device_pts_us": None,
        "usb_packet_host_ns": None, "usb_sof": None,
    }
    if len(payload) < 12:
        return dict(result, metadata_status="empty_or_short_header")
    host_ns, sof, length, flags = struct.unpack_from("<QHBB", payload)
    if length < 2:
        return dict(result, metadata_status="invalid_header_length")
    # UVCH strips extended bytes even when bHeaderLength announces a vendor extension.
    header = payload[10:10 + (length if fmt == "D4XX" else min(length, 12))]
    if len(header) < min(length, 12):
        return dict(result, metadata_status="truncated_header")
    result.update(usb_packet_host_ns=host_ns, usb_sof=sof, uvc_flags=flags)
    if flags & 0x40:
        return dict(result, metadata_status="uvc_error_flag")
    if flags & 4 and len(header) >= 6:
        result["device_pts_us"] = struct.unpack_from("<I", header, 2)[0]
    offset = 2 + (4 if flags & 4 else 0) + (6 if flags & 8 else 0)
    while fmt == "D4XX" and offset + 8 <= len(header):
        ident, size = struct.unpack_from("<II", header, offset)
        if size < 8 or offset + size > len(header):
            break
        if ident == 0x80000001 and size >= 20:
            version, valid, counter = struct.unpack_from("<III", header, offset + 8)
            if version == 1 and valid & 1:
                result["device_frame_counter"] = counter
            break
        offset += size
    status = "ok"
    if result["device_frame_counter"] is None:
        status = "device_counter_unavailable"
    if result["device_pts_us"] is None:
        status = "device_pts_unavailable" if status == "ok" else "counter_and_pts_unavailable"
    return dict(result, metadata_status=status)


class MetadataReader:
    def __init__(self, video):
        self.lib = C.CDLL(str(Path(__file__).with_name("_camera_metadata.so")), use_errno=True)
        self.lib.meta_open.argtypes = [C.c_char_p, C.POINTER(C.c_uint32)]
        self.lib.meta_open.restype = C.c_void_p
        self.lib.meta_next.argtypes = [C.c_void_p, C.POINTER(C.c_uint64), C.POINTER(C.c_uint32),
                                       C.POINTER(C.c_uint32), C.c_void_p, C.c_size_t]
        self.lib.meta_next.restype = C.c_int
        self.lib.meta_close.argtypes = [C.c_void_p]
        self.lib.meta_close.restype = None
        self.node = metadata_node(video)
        fmt = C.c_uint32()
        self.handle = self.lib.meta_open(self.node.encode(), C.byref(fmt))
        if not self.handle:
            raise OSError(C.get_errno(), "metadata device could not stream")
        self.format = fmt.value.to_bytes(4, "little").decode("ascii")
        self.payload = C.create_string_buffer(65536)
        self.stamp, self.seq, self.flags = C.c_uint64(), C.c_uint32(), C.c_uint32()

    def drain(self):
        while True:
            n = self.lib.meta_next(self.handle, C.byref(self.stamp), C.byref(self.seq),
                                   C.byref(self.flags), self.payload, len(self.payload))
            if n == -errno.EAGAIN:
                return
            if n < 0:
                raise OSError(-n, "metadata dequeue")
            data = decode(self.payload[:n], self.format)
            if self.flags.value & 0x40:  # V4L2_BUF_FLAG_ERROR
                data.update(metadata_status="v4l2_error_flag", device_frame_counter=None, device_pts_us=None)
            yield dict(data, v4l2_timestamp_us=self.stamp.value, v4l2_sequence=self.seq.value,
                       v4l2_buffer_flags=self.flags.value)

    def close(self):
        if self.handle:
            self.lib.meta_close(self.handle)
            self.handle = None


class TimingLog:
    def __init__(self, video, path):
        self.path = Path(path)
        self.video = video
        self.reader = None
        self.error = None
        try:
            self.reader = MetadataReader(video)
        except (OSError, ValueError) as exc:
            self.error = str(exc)
        self.pending = Queue(maxsize=256)
        self.finished = Event()
        self.dropped = 0
        self.capture_error = None
        self.thread = Thread(target=self._run, daemon=True, name="camera-timing-log")
        self.thread.start()

    def record(self, sequence, started, returned, driver_ms):
        # The OpenCV V4L2 backend exposes the timestamp of the buffer just dequeued.
        stamp = round(driver_ms * 1000) if driver_ms is not None and math.isfinite(driver_ms) and driver_ms > 0 else None
        try:
            self.pending.put_nowait(dict(sequence=sequence, read_started_monotonic_ns=started,
                host_monotonic_ns=returned, v4l2_timestamp_us=stamp))
        except Full:
            self.dropped += 1

    def _run(self):
        try:
            with self.path.open("x", encoding="utf8", buffering=1) as output:
                self._write(output)
        except (OSError, ValueError) as exc:
            self.error = str(exc)
            print("camera timing log:", self.error, file=sys.stderr)
        finally:
            if self.reader:
                self.reader.close()

    def _write(self, output):
        def emit(row):
            output.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")

        try:
            packet_clock = Path("/sys/module/uvcvideo/parameters/clock").read_text().strip()
        except OSError:
            packet_clock = "unknown"
        emit(dict(kind="format", version=1, video=Path(self.video).name,
            metadata_node=Path(self.reader.node).name if self.reader else None,
            metadata_format=self.reader.format if self.reader else None, error=self.error,
            association="same V4L2 timeval in microseconds, exact within this stream",
            device_clock="RealSense hardware clock, UVC PTS in us, wraps at 2^32",
            device_counter="Intel Capture Timing flag bit 0, wraps at 2^32",
            host_clock="CLOCK_MONOTONIC", usb_packet_clock=packet_clock,
            v4l2_clock="per-buffer flags: timestamp mask 0xe000 (0x2000 MONOTONIC), source mask 0x70000 (0x10000 SOE)"))
        video_rows = []
        meta_rows = {}
        status = self.error
        while True:
            try:
                video_rows.append(self.pending.get(timeout=0.015))
                while True:
                    video_rows.append(self.pending.get_nowait())
            except Empty:
                pass
            if self.reader:
                try:
                    for meta in self.reader.drain():
                        stamp = meta["v4l2_timestamp_us"]
                        if stamp in meta_rows:
                            meta["metadata_status"] = "duplicate_metadata_timestamp"
                        meta_rows[stamp] = meta
                except OSError as exc:
                    status = str(exc)
                    self.reader.close()
                    self.reader = None
            now = time.monotonic_ns()
            closing = self.finished.is_set() and self.pending.empty()
            waiting = []
            for row in video_rows:
                stamp = row["v4l2_timestamp_us"]
                meta = meta_rows.get(stamp)
                if meta and meta["metadata_status"] != "duplicate_metadata_timestamp":
                    meta_rows.pop(stamp)
                    emit(dict(kind="frame", **{**row, **meta}))
                elif closing or status or now - row["host_monotonic_ns"] > 250_000_000:
                    reason = status or ("opencv_buffer_time_unavailable" if stamp is None else
                                        "duplicate_metadata_timestamp" if meta else "no_exact_metadata_match")
                    emit(dict(row, kind="frame", metadata_status=reason, device_frame_counter=None,
                              device_pts_us=None, v4l2_sequence=None))
                else:
                    waiting.append(row)
            video_rows = waiting
            # Preserve hardware events that never acquired a matching application image.
            while meta_rows and (len(meta_rows) > 32 or closing):
                key = next(iter(meta_rows))
                emit(dict(meta_rows.pop(key), kind="metadata_only"))
            if closing:
                emit(dict(kind="end", diagnostic_queue_drops=self.dropped, error=status, capture_error=self.capture_error))
                return

    def close(self, capture_error=None):
        self.capture_error = capture_error
        self.finished.set()
        self.thread.join(timeout=1)
