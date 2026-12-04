"""Receive the six drive enable bits and six speed channels on a SocketCAN interface."""
import collections
import datetime
import json
import socket
import struct
import sys
import time


def sample(interface):
    start = time.time_ns()
    stop = time.monotonic() + 3.0
    flags = [collections.Counter() for _ in range(6)]
    speeds = [[] for _ in range(6)]
    last = [None] * 6
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as bus:
        ids = list(range(0x251, 0x257)) + list(range(0x261, 0x267))
        bus.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER,
                       b''.join(struct.pack('=II', i, 0xe00007ff) for i in ids))
        bus.bind((interface,))
        bus.settimeout(.15)
        while time.monotonic() < stop:
            try:
                frame = bus.recv(16)
            except socket.timeout:
                continue
            can_id, dlc, data = struct.unpack('=IB3x8s', frame)
            if dlc != 8:
                continue
            if 0x261 <= can_id <= 0x266:
                j = can_id - 0x261
                flags[j][hex(data[5])] += 1
                last[j] = dict(enabled=bool(data[5] & 0x40), received_ns=time.time_ns())
            elif 0x251 <= can_id <= 0x256:
                speeds[can_id - 0x251].append(abs(int.from_bytes(data[:2],'big',signed=True)))
    def stamp(ns):
        return datetime.datetime.fromtimestamp(ns / 1e9, datetime.timezone.utc).astimezone().isoformat(timespec='milliseconds')
    return dict(start=stamp(start),end=stamp(time.time_ns()),drivers=flags,last=last,
                speed_count=list(map(len,speeds)),
                speed_abs_max_raw=[max(values,default=None) for values in speeds])


if __name__ == '__main__':
    print(json.dumps(sample(sys.argv[1])))
