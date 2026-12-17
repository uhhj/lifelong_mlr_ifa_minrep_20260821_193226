"""Passive status sample using the same identifiers as the console."""
import json,socket,collections,time
from pathlib import Path
def stats():
    return [int((Path('/sys/class/net/can0/statistics')/k).read_text())for k in ('rx_packets','tx_packets','rx_errors','tx_errors')]
before=stats()
frames=collections.defaultdict(collections.Counter)
with socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW) as bus:
    bus.bind(('can0',))
    bus.settimeout(.1)
    end=time.monotonic()+2
    while time.monotonic()<end:
        try:
            raw=bus.recv(72)
        except socket.timeout:
            continue
        ident=int.from_bytes(raw[:4],'little')
        if ident==0x2a1:
            frames['status'][raw[8:16].hex()]+=1
        if 0x261<=ident<=0x266:
            frames[str(ident-0x260)][hex(raw[13])]+=1
print(json.dumps(dict(observed=time.strftime('%Y-%m-%d %H:%M:%S %z'),frames=frames,delta=[j-i for j,i in zip(stats(),before)])))
