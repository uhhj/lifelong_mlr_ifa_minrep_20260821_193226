import collections
import datetime
import json
from pathlib import Path
import socket
import struct
import time

def ts():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")

def stats():
    return {k:int((Path("/sys/class/net/can0/statistics")/k).read_text())
            for k in ("rx_packets","tx_packets","rx_errors","tx_errors")}

def ranges(rows, names):
    return {k:[min(values),max(values)] for k, values in zip(names,zip(*rows))}

def collect():
    start=ts()
    before=stats()
    seen=collections.Counter()
    commands=collections.Counter()
    low=collections.defaultdict(collections.Counter)
    j5_slow=collections.Counter()
    j5_fast=[]
    j5_angle=[]
    with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as sock:
        sock.setsockopt(socket.SOL_CAN_RAW,2,struct.pack("=I",0x1FFFFFFF))
        sock.bind(("can0",))
        until=time.monotonic()+8
        while time.monotonic()<until:
            sock.settimeout(max(.001,until-time.monotonic()))
            try:
                raw=sock.recv(32)
            except socket.timeout:
                break
            cid,n,data=struct.unpack("=IB3x8s",raw)
            seen[f"{cid:#x}"]+=1
            if 0x150<=cid<=0x15f or cid in (0x470,0x471):
                commands[f"{cid:#x}"]+=1
            elif 0x261<=cid<=0x266 and n==8:
                low[f"J{cid-0x260}"][f"{data[5]:#04x}"]+=1
                if cid==0x265:
                    j5_slow[data.hex()]+=1
            elif cid==0x255 and n==8:
                velocity,current,encoder_raw=struct.unpack(">hhi",data)
                j5_fast.append((velocity/1000,current,encoder_raw))
            elif cid==0x2a7 and n==8:
                j5_angle.append(struct.unpack(">i",data[:4])[0]/1000)
    end=ts()
    after=stats()
    return dict(start=start,end=end,interface_stats={key:after[key]-before[key] for key in before},
                frames_drives=low,j5_low_raw=j5_slow,
                j5_high=ranges(j5_fast,("speed_rad_s","current_field_mA","encoder_raw")),
                j5_high_frames=len(j5_fast),j5_joint_deg=ranges([(q,) for q in j5_angle],("reported",)),
                other_control_frames=commands,error_frames=sum(n for frame,n in seen.items() if int(frame,16)&0x20000000),
                host_send_calls=0)
print(json.dumps(collect(),ensure_ascii=True))
