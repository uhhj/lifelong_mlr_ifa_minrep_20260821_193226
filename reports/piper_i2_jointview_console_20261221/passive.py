"""Sample only arm status, drive state and feedback counts without issuing a CAN frame."""
from stage import *
import socket, time, struct, datetime
from collections import Counter

def sample():
    tx=Path('/sys/class/net/can0/statistics/tx_packets')
    before=int(tx.read_text())
    status=Counter()
    drives={i:Counter()for i in range(0x261,0x267)}
    pos=Counter()
    ids=(0x2a1,0x2a5,0x2a6,0x2a7,*drives)
    with socket.socket(socket.PF_CAN,socket.SOCK_RAW,socket.CAN_RAW)as rx:
        rx.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FILTER,b''.join(struct.pack('=II',cid,0xc00007ff)for cid in ids))
        rx.bind(('can0',))
        rx.settimeout(.15)
        end=time.monotonic()+1.5
        while time.monotonic()<end:
            try:packet=rx.recv(16)
            except socket.timeout:continue
            cid,n,data=struct.unpack('=IB3x8s',packet)
            if n!=8:continue
            if cid==0x2a1:status[data.hex()]+=1
            elif cid in drives:drives[cid][hex(data[5])]+=1
            else:pos[hex(cid)]+=1
    frame=dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
             status=dict(status),motors={hex(k):dict(v)for k,v in drives.items()},pairs=dict(pos),
             tx_delta=int(tx.read_text())-before,source=digest(Path(__file__)))
    print(json.dumps(frame))
    if '--record'in sys.argv:record(ROOT/'passive_status.json',frame)
if __name__=='__main__':sample()
