"""Read PiPER frames from an already-up SocketCAN interface. No writes to the bus."""

from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import socket
import struct
import sys
import time


JOINTS = range(0x2A5, 0x2A8)
DRIVES = range(0x261, 0x267)
MOTORS = range(0x251, 0x257)
COMMANDS = {*range(0x150, 0x160), 0x470, 0x471}
LINK_STATS = ('rx_packets', 'tx_packets', 'rx_errors', 'tx_errors', 'rx_dropped')
FRAME = struct.Struct('=IB3x8s')


def sample(interface, seconds):
    statistics = Path('/sys/class/net') / interface / 'statistics'

    def counters():
        return {k: int((statistics / k).read_text()) for k in LINK_STATS}

    def timestamp():
        return datetime.now().astimezone().isoformat(timespec='milliseconds')

    frames = defaultdict(Counter)
    initial = counters()
    with socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW) as source:
        source.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_ERR_FILTER, struct.pack('=I', 0x1FFFFFFF))
        source.bind((interface,))
        source.settimeout(.2)
        began = timestamp()
        until = time.monotonic() + seconds
        while time.monotonic() < until:
            try:
                raw = source.recv(FRAME.size)
            except TimeoutError:
                continue
            code, width, payload = FRAME.unpack(raw)
            frames[code][payload[:width]] += 1
        ended = timestamp()
    final = counters()

    def span(values):
        return [min(values), max(values)]

    joints = []
    for code in JOINTS:
        fields = [struct.unpack('>ii', val) for val in frames[code] if len(val) == 8]
        joints.extend(span(list(axis)) for axis in zip(*fields))
    status_frames = frames[0x2A1]
    status = Counter()
    for raw, count in status_frames.items():
        if len(raw) == 8:
            status[raw.hex()] += count
    drives = {}
    for code in DRIVES:
        flags = Counter()
        for raw, count in frames[code].items():
            if len(raw) == 8:
                flags[f'{raw[5]:02x}'] += count
        drives[code - 0x260] = dict(flags=flags, samples=sum(flags.values()))
    motors = {}
    for code in MOTORS:
        decoded = [(struct.unpack('>hhi', raw), samples) for raw, samples in frames[code].items() if len(raw) == 8]
        if decoded:
            motors[code - 0x250] = dict(samples=sum(n for _, n in decoded),
                                       nonzero_speed=sum(n for v, n in decoded if v[0]),
                                       speed_raw=span([v[0] for v, _ in decoded]),
                                       encoder_raw=span([v[2] for v, _ in decoded]))
    return dict(start=began, end=ended, sample_seconds=seconds, status_hex=status,
                position_mdeg=joints, motor_low_speed=drives, motor_high_speed=motors,
                standard_command_frames=sum(sum(frames[c].values()) for c in COMMANDS),
                error_frames=sum(sum(n.values()) for c, n in frames.items() if c & 0x20000000),
                joint_feedback_frames={f'{c:03x}': sum(frames[c].values()) for c in JOINTS},
                link_delta={k: final[k] - initial[k] for k in initial})


if __name__ == '__main__':
    print(json.dumps(sample(sys.argv[1], float(sys.argv[2]))), flush=True)
