import json
import socket
import struct
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

def stamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")

def stats():
    root=Path("/sys/class/net/can0/statistics")
    return {key:int((root/key).read_text()) for key in ("rx_packets","tx_packets","rx_errors","tx_errors")}

def sample():
    start=stamp()
    counts={str(i):Counter() for i in range(1,7)}
    latest={}
    arm=Counter()
    last_arm=None
    root=Path("/sys/class/net/can0")
    report=dict(window_start=start,channel="can0",ifindex=int((root/"ifindex").read_text()),
                socket_tx_calls=0)
    before=stats()
    try:
        with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as can:
            masks=struct.pack("=II",0x2a1,0xC00007FF)+b"".join(
                struct.pack("=II",i,0xC00007FF) for i in range(0x261,0x267))
            can.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,masks)
            can.bind(("can0",))
            deadline=time.monotonic()+2.5
            while time.monotonic()<deadline:
                can.settimeout(max(.001,deadline-time.monotonic()))
                try:
                    frame=can.recv(32)
                except TimeoutError:
                    break
                ident,length,data=struct.unpack("=IB3x8s",frame)
                if ident==0x2a1 and length==8:
                    raw=data.hex()
                    arm[raw]+=1
                    last_arm=dict(time=stamp(),status_byte=data[1],raw=raw)
                elif 0x261<=ident<=0x266 and length==8:
                    axis=str(ident-0x260)
                    flags=data[5]
                    counts[axis][f"0x{flags:02x}"]+=1
                    latest[axis]=dict(time=stamp(),flags=flags,enabled=bool(flags&0x40))
    except OSError as error:
        report["socket_error"]=str(error)
    after=stats()
    report.update(window_end=stamp(),delta={key:after[key]-before[key] for key in before},
                  frames_by_drive_status=counts,latest_drives=latest,arm_feedback_counts=arm,last_arm_feedback=last_arm)
    return report

print(json.dumps(sample(),ensure_ascii=True))
