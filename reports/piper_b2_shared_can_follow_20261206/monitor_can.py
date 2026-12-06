"""Passively record PiPER leader targets and follower feedback on shared can0."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import socket
import struct
import time


PORT = "can0"
GROUP_NS = 3_000_000
SAMPLE_SECONDS = 180
JOINT_IDS = {"target": (0x155, 0x156, 0x157), "feedback": (0x2A5, 0x2A6, 0x2A7)}
IDS = (*JOINT_IDS["target"], *JOINT_IDS["feedback"], 0x151, 0x159, 0x2A1, *range(0x261, 0x267))
WIRE = struct.Struct("=IB3x8s")
TIMESPEC = struct.Struct("@ll")
TIMESTAMP = getattr(socket, "SO_TIMESTAMPNS", 35)
OVERFLOW = getattr(socket, "SO_RXQ_OVFL", 40)
BEIJING = timezone(timedelta(hours=8))


def send_count():
    return int((Path("/sys/class/net") / PORT / "statistics/tx_packets").read_text())


def emit(kind, **fields):
    print(json.dumps({"kind": kind, **fields}, separators=(",", ":")), flush=True)


def main():
    groups = {kind: [] for kind in JOINT_IDS}
    complete = Counter()
    incomplete = Counter()
    drive = Counter()
    arm = Counter()
    origin = Counter()
    controls = Counter()
    drops = errors = 0
    tx_start = send_count()
    ready = False

    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as listener:
        filters = b"".join(struct.pack("=II", cid, 0xC00007FF) for cid in IDS)
        listener.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
        listener.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_ERR_FILTER, struct.pack("=I", 0x1FFFFFFF))
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
        listener.setsockopt(socket.SOL_SOCKET, TIMESTAMP, 1)
        listener.setsockopt(socket.SOL_SOCKET, OVERFLOW, 1)
        listener.bind((PORT,))
        listener.settimeout(0.25)
        started = time.monotonic()
        last_report = started
        while (now := time.monotonic()) - started < SAMPLE_SECONDS:
            if now - last_report >= 1:
                emit("status", seconds=round(now - started, 1), complete=complete, incomplete=incomplete,
                     controls=controls, errors=errors, drops=drops, drive=drive, arm=arm,
                     host_echo=origin.get("host_echo", 0), host_tx_delta=send_count() - tx_start)
                last_report = now
            try:
                raw, ancillary, flags, _ = listener.recvmsg(WIRE.size, 128)
            except socket.timeout:
                continue
            if flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC):
                drops += 1
                continue
            cid, length, data = WIRE.unpack(raw)
            if cid & 0x20000000:
                errors += 1
                continue
            if flags & socket.MSG_DONTROUTE:
                origin["host_echo"] += 1
                continue
            if length != 8:
                continue
            stamp = None
            for level, key, value in ancillary:
                if level == socket.SOL_SOCKET and key == TIMESTAMP:
                    seconds, nanos = TIMESPEC.unpack_from(value)
                    stamp = seconds * 1_000_000_000 + nanos
                if level == socket.SOL_SOCKET and key == OVERFLOW:
                    drops = max(drops, struct.unpack_from("=I", value)[0])
            if stamp is None:
                raise RuntimeError("CAN frame missing kernel timestamp")
            if cid in (0x151, 0x159):
                controls[hex(cid)] += 1
            elif cid == 0x2A1:
                arm[f"{data[1]:02x}/{data[6]:02x}{data[7]:02x}"] += 1
            elif 0x261 <= cid <= 0x266:
                drive[f"J{cid - 0x260}/{data[5]:02x}"] += 1
            else:
                kind = "target" if cid in JOINT_IDS["target"] else "feedback"
                ids = JOINT_IDS[kind]
                packet = groups[kind]
                if packet and stamp - packet[0][0] > GROUP_NS:
                    incomplete[kind] += 1
                    packet.clear()
                if cid == ids[0] and packet:
                    incomplete[kind] += 1
                    packet.clear()
                if cid != ids[len(packet)]:
                    incomplete[kind] += 1
                    packet.clear()
                    continue
                packet.append((stamp, struct.unpack(">ii", data)))
                if len(packet) == len(ids):
                    complete[kind] += 1
                    if not ready and kind == "feedback":
                        emit("ready", port=PORT, observed_at=datetime.now(BEIJING).isoformat(timespec="seconds"))
                        ready = True
                    emit(kind, ns=stamp, mdeg=[value for _, pair in packet for value in pair])
                    packet.clear()


if __name__ == "__main__":
    main()
