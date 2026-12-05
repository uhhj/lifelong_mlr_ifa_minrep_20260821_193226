"""Observe SocketCAN control frames and originating-host markers without sending."""
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import socket
import struct
import time

def stamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")

def stats():
    keys=("rx_packets","tx_packets","rx_errors","tx_errors")
    return {k:int((Path("/sys/class/net/can0/statistics")/k).read_text()) for k in keys}

start=stamp()
old=stats()
counts=Counter()
drive=Counter()
outgoing=Counter()
ctl=Counter()
samples=[]
error_frames=0
with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as can:
    can.setsockopt(socket.SOL_CAN_RAW,2,struct.pack("=I",0x1fffffff))
    can.bind(("can0",))
    end=time.monotonic()+30
    while time.monotonic()<end:
        can.settimeout(max(.001,end-time.monotonic()))
        try:
            frame, ancillary, flags, address=can.recvmsg(72,0)
        except socket.timeout:
            break
        can_id, size, data=struct.unpack("=IB3x8s",frame[:16])
        if can_id & 0x20000000:
            error_frames+=1
            continue
        id_text=f"0x{can_id:03x}"
        counts[id_text]+=1
        local=bool(flags & socket.MSG_DONTROUTE)
        if local:
            outgoing[id_text]+=1
        if (0x150<=can_id<=0x15f) or (0x470<=can_id<=0x479) or local:
            ctl[id_text]+=1
            if len(samples)<120:
                samples.append(dict(time=stamp(),can_id=id_text,data=data[:size].hex(),locally_generated=local))
        if 0x261<=can_id<=0x266 and size==8:
            drive[f"J{can_id-0x260}:0x{data[5]:02x}"]+=1
after=stats()
print(json.dumps(dict(start=start,end=stamp(),socket_send_calls=0,
                      counters_delta={k:after[k]-old[k] for k in old},frames=counts,
                      drive_flags=drive,error_frames=error_frames,local_by_id=outgoing,
                      control_interval_candidates=ctl,samples=samples)))
