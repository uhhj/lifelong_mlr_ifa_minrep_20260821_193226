"""Recompute the 2026-12-07 J5 incident from an existing receive-only archive."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path


LOCAL_TIME = timezone(timedelta(hours=8))
RECORD_SIZE = 32
HOST_ECHO = 4
CONTROL_IDS = {0x150, 0x151, 0x155, 0x156, 0x157, 0x159, 0x470, 0x471, 0x472, 0x473, 0x475, 0x477, 0x47E}


def moment(clock):
    at = datetime.fromisoformat('2026-12-07T' + clock).replace(tzinfo=LOCAL_TIME)
    return int(at.timestamp()) * 1_000_000_000 + at.microsecond * 1_000


def stamp(ns):
    seconds, remainder = divmod(ns, 1_000_000_000)
    dt = datetime.fromtimestamp(seconds, LOCAL_TIME).replace(microsecond=remainder // 1000)
    return dt.isoformat(timespec='milliseconds')


def signed(data):
    return int.from_bytes(data, 'big', signed=True)


def saved_frames(folder, first, last):
    for item in sorted(folder.glob('frames-*.bin')):
        with item.open('rb') as stream:
            size = item.stat().st_size // RECORD_SIZE * RECORD_SIZE
            if not size or int.from_bytes(stream.read(8), 'little') > last:
                continue
            stream.seek(size - RECORD_SIZE)
            if int.from_bytes(stream.read(8), 'little') < first:
                continue
            stream.seek(0)
            data = memoryview(stream.read(size))
            for offset in range(0, len(data) - RECORD_SIZE + 1, RECORD_SIZE):
                row = data[offset:offset + RECORD_SIZE]
                ts = int.from_bytes(row[:8], 'little')
                if first <= ts <= last and row[20] == 0:
                    cid = int.from_bytes(row[16:20], 'little')
                    flags = int.from_bytes(row[22:24], 'little')
                    yield ts, cid, row[21], flags, row[24:32]


def verify(folder):
    j5 = []
    drive = defaultdict(list)
    motor = []
    startup_arm = defaultdict(list)
    commands = defaultdict(list)
    errors = Counter()
    system = Counter()
    early = moment('13:14:30.220')
    late = moment('13:14:30.450')
    fast_start = moment('13:17:48.000')
    fast_end = moment('13:17:53.000')
    for ts, cid, length, flags, payload in saved_frames(folder, moment('13:14:09.900'), moment('13:24:02')):
        if cid & 0x20000000:
            errors[stamp(ts)[:19]] += 1
        elif cid in CONTROL_IDS:
            key = f"{'host' if flags & HOST_ECHO else 'bus'}:{cid:#x}"
            commands[key].append([stamp(ts), payload[0], payload[1]])
        elif length == 8 and not flags & HOST_ECHO:
            if cid == 0x2A7:
                j5.append((ts, signed(payload[:4]), signed(payload[4:])))
            if 0x261 <= cid <= 0x266:
                series = drive[cid - 0x260]
                if not series or series[-1][1] != payload[5]:
                    series.append((ts, payload[5], int.from_bytes(payload[:2], 'big')))
            if cid == 0x255 and ((early <= ts <= late) or (fast_start <= ts <= fast_end)):
                motor.append((ts, signed(payload[:2]), signed(payload[4:])))
            if 0x2A5 <= cid <= 0x2A7 and early <= ts <= late:
                startup_arm[cid].append((ts, signed(payload[:4]), signed(payload[4:])))
            if cid == 0x2A1 and fast_start <= ts <= fast_end:
                system[payload.hex()] += 1

    def motion_steps(rows):
        return [(abs(b[1]-a[1]), a, b) for a, b in zip(rows, rows[1:]) if 0 < b[0]-a[0] < 30_000_000]

    def angle_row(row):
        return [stamp(row[0]), row[1] / 1000, row[2] / 1000]

    def motion_row(event):
        magnitude, before, after = event
        return [magnitude/1000, angle_row(before), angle_row(after), round((after[0]-before[0])/1e6,3)]

    def motor_row(row):
        return [stamp(row[0]), row[1], row[2]]

    active = [row for row in j5 if fast_start <= row[0] <= fast_end]
    rapid = [step for step in motion_steps(active) if step[0] > 1500]
    strongest = max(rapid)
    burst_begin, burst_end = strongest[1][0] - 100_000_000, strongest[2][0] + 100_000_000
    burst_motor = [row for row in motor if burst_begin <= row[0] <= burst_end]
    burst_joint = [row for row in active if burst_begin <= row[0] <= burst_end]
    return dict(
        first_last_joint=[angle_row(j5[0]),angle_row(j5[-1])], joint_count=len(j5),
        max_feedback_gap_ms=round(max(b[0]-a[0] for a,b in zip(j5,j5[1:]))/1e6,3),
        largest_enabled_j5_step=motion_row(strongest), first_rapid_step=motion_row(rapid[0]),
        n_rapid_steps=len(rapid),
        burst_j5_min_max=[angle_row(min(burst_joint,key=lambda row:row[1])),
                          angle_row(max(burst_joint,key=lambda row:row[1]))],
        burst_max_abs_speed=motor_row(max(burst_motor,key=lambda row:abs(row[1]))),
        burst_motor_start_end=[motor_row(burst_motor[0]),motor_row(burst_motor[-1])],
        drive_transitions={f'J{axis}': [[stamp(ts),f'{value:#04x}',voltage/10]
                                     for ts,value,voltage in transitions] for axis,transitions in sorted(drive.items())},
        startup_max_angle_steps={hex(cid): motion_row(max(motion_steps(rows)))
                                 for cid,rows in startup_arm.items()},
        startup_both_angle_fields_zero={hex(cid):sum(row[1:]==(0,0) for row in rows)
                                       for cid,rows in startup_arm.items()},
        command_counts={key:len(values) for key,values in commands.items()},
        commands={key:values[:10] for key,values in commands.items()},
        can_error_seconds=dict(errors), system_feedback_in_motion_window=system,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(args.archive), ensure_ascii=False))


if __name__ == '__main__':
    main()
