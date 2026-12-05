"""Read coherent six-axis position and drive status without sending CAN frames."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import socket
import struct
import time

def timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")

def stats():
    root=Path("/sys/class/net/can0/statistics")
    return {key:int((root/key).read_text()) for key in ("rx_packets","tx_packets","rx_errors","tx_errors")}

def sample():
    start=timestamp()
    before=stats()
    joint_ids=(0x2a5,0x2a6,0x2a7)
    ids=(0x2a1,*joint_ids,*range(0x261,0x267))
    frames=Counter()
    drives={}
    arm_status=None
    pending=[]
    position=None
    coherent=0
    error=None
    try:
        with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as can:
            can.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,b"".join(
                struct.pack("=II",cid,0xc00007ff) for cid in ids))
            can.bind(("can0",))
            until=time.monotonic()+2.5
            while time.monotonic()<until:
                can.settimeout(max(.001,until-time.monotonic()))
                try:
                    msg=can.recv(32)
                except socket.timeout:
                    break
                cid,size,data=struct.unpack("=IB3x8s",msg)
                if size!=8:
                    continue
                frames[f"0x{cid:x}"]+=1
                if cid==0x2a1:
                    arm_status=dict(time=timestamp(),payload=data.hex())
                elif 0x261<=cid<=0x266:
                    flags=data[5]
                    drives[f"J{cid-0x260}"]=dict(time=timestamp(),status=f"0x{flags:02X}",enabled=bool(flags&0x40))
                elif cid==joint_ids[0]:
                    pending=[struct.unpack(">ii",data)]
                    pending_at=time.monotonic_ns()
                elif pending and cid==joint_ids[len(pending)] and time.monotonic_ns()-pending_at<=3_000_000:
                    pending.append(struct.unpack(">ii",data))
                    if len(pending)==3:
                        position=dict(time=timestamp(),degrees=[value/1000 for pair in pending for value in pair])
                        coherent+=1
                        pending=[]
                else:
                    pending=[]
    except OSError as exc:
        error=str(exc)
    after=stats()
    return dict(start=start,end=timestamp(),interface="can0",flags=(Path("/sys/class/net/can0/flags").read_text().strip()),
                counts=frames,coherent_pose_sets=coherent,latest_pose=position,latest_drives=drives,
                arm_status=arm_status,delta={key:after[key]-before[key] for key in before},
                socket_send_calls=0,socket_error=error)

print(json.dumps(sample(),ensure_ascii=True))
