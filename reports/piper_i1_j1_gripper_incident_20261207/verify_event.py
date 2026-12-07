"""Recompute the J1 and native gripper timeline from stored CAN telemetry."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path


TZ = timezone(timedelta(hours=8))
CONTROL = {0x150,0x151,0x155,0x156,0x157,0x159,0x470,0x471,0x472,0x473,0x475,0x477,0x47e}


def ns(clock):
    at = datetime.fromisoformat('2026-12-07T'+clock).replace(tzinfo=TZ)
    return int(at.timestamp())*10**9 + at.microsecond*1000


def stamp(value):
    whole, rest = divmod(value,10**9)
    return datetime.fromtimestamp(whole,TZ).replace(microsecond=rest//1000).isoformat(timespec='milliseconds')


def uint(field):
    return int.from_bytes(field,'big')


def sint(field):
    return int.from_bytes(field,'big',signed=True)


def records(path, start, stop):
    size = path.stat().st_size//32*32
    if not size:
        return
    with path.open('rb') as stream:
        if int.from_bytes(stream.read(8),'little') > stop:
            return
        stream.seek(size-32)
        if int.from_bytes(stream.read(8),'little') < start:
            return
        stream.seek(0)
        data = memoryview(stream.read(size))
    for offset in range(0,len(data)-31,32):
        row = data[offset:offset+32]
        wall = int.from_bytes(row[:8],'little')
        if start<=wall<=stop and not row[20] and row[21]==8:
            yield wall,int.from_bytes(row[16:20],'little'),int.from_bytes(row[22:24],'little'),row[24:]


def recompute(archive):
    start,stop=ns('13:46:43.000'),ns('13:47:20.000')
    motor=[]
    angles=[]
    drives=defaultdict(list)
    errors=[]
    control=Counter()
    gripper=Counter()
    grip_edges=[]
    for path in sorted(archive.glob('frames-*.bin')):
        for wall,cid,flags,payload in records(path,start,stop):
            if cid & 0x20000000:
                errors.append([stamp(wall),hex(cid&0x1fffffff),payload[2]])
            elif cid in CONTROL:
                control[f'{"host" if flags&4 else "bus"}:{cid:#x}']+=1
            elif not flags&4:
                if cid==0x2a5:
                    angles.append((wall,sint(payload[:4])/1000,sint(payload[4:])/1000))
                elif cid==0x251:
                    motor.append((wall,sint(payload[:2])/1000,sint(payload[4:])/1000))
                elif 0x261<=cid<=0x266:
                    drives[cid-0x260].append((wall,uint(payload[:2])/10,f'{payload[5]:#04x}'))
                elif cid==0x2a8:
                    gripper[f'{payload[6]:#04x}']+=1
                    grip_edges.append([stamp(wall),f'{payload[6]:#04x}',sint(payload[:4])/1000])

    def show(row):
        return [stamp(row[0]),*row[1:]]

    first_move=next((a,b) for a,b in zip(angles,angles[1:]) if abs(a[1]-b[1])>0.1)
    j1_min=min(angles,key=lambda row:row[1])
    fault_index=next(i for i,value in enumerate(drives[1]) if value[2]=='0xa4')
    before_fault_raw=drives[1][fault_index-1]
    fault_raw=drives[1][fault_index]
    before_voltage={f'J{axis}': sorted(set(row[1] for row in series if row[0]<=fault_raw[0]))
                    for axis,series in drives.items()}
    late_voltage={f'J{axis}': [show(row) for row in series if row[1]<20][-6:]
                  for axis,series in drives.items() if any(row[1]<20 for row in series)}
    fast=[row for row in motor if first_move[0][0]<=row[0]<=j1_min[0]]
    return dict(window=[stamp(start),stamp(stop)], first_rapid_pair=[show(row) for row in first_move],
                min_j1=show(j1_min), excursion_deg=round(first_move[0][1]-j1_min[1],3),
                excursion_duration_ms=round((j1_min[0]-first_move[0][0])/1e6,3),
                motor_before_peak_end=[show(row) for row in (fast[0],min(fast,key=lambda row:row[1]),fast[-1])],
                last_j1_enabled=show(before_fault_raw), first_j1_fault=show(fault_raw),
                last_joint_feedback=show(angles[-1]), largest_joint_gap_ms=round(max(b[0]-a[0] for a,b in zip(angles,angles[1:]))/1e6,3),
                drive_voltages_reported_through_first_j1_fault=before_voltage,
                late_drive_voltage_readback_under_20=late_voltage,
                last_drive_reports={f'J{axis}':show(rows[-1]) for axis,rows in sorted(drives.items())},
                command_counts=control, errors=errors, gripper_status_counts=gripper,
                gripper_feedback_edges=[grip_edges[0],grip_edges[-1]])


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument('archive',type=Path)
    print(json.dumps(recompute(args.parse_args().archive),ensure_ascii=False))


if __name__ == '__main__':
    main()
