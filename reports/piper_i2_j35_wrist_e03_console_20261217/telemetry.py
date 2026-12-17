"""Read only current broker telemetry, CAN counters and feedback identifiers."""
import json,sys,socket,time
from pathlib import Path
from collections import Counter
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
from pika_usb17 import PikaUsb17
def counters():
    root=Path('/sys/class/net/can0/statistics')
    return [int((root/k).read_text())for k in ['rx_packets','tx_packets','rx_errors','tx_errors']]
def audit():
    start=counters()
    count=Counter()
    data=[]
    g=PikaUsb17()
    try:
        with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as bus:
            bus.bind(('can0',))
            bus.settimeout(.05)
            t=time.monotonic()
            due=t
            while time.monotonic()-t<2:
                if time.monotonic()>=due:
                    row=g.read()
                    if row:data.append(row)
                    due=time.monotonic()+.09
                try:msg=bus.recv(72)
                except socket.timeout:continue
                ident=int.from_bytes(msg[:4],'little')
                if ident in (0x2a1,0x2a5,0x2a6,0x2a7):count[hex(ident)]+=1
    finally:
        g.close()
    return dict(time=time.strftime('%Y-%m-%d %H:%M:%S %z'),counters=[x-y for x,y in zip(counters(),start)],ids=count,
            usb_unique_reports=len(set(q[0]for q in data)),latest_age_ms=round((time.monotonic_ns()-data[-1][0])/1e6,2) if data else None,
            opening_mm=round(data[-1][1],3) if data else None)
if __name__=='__main__':print(json.dumps(audit()))
