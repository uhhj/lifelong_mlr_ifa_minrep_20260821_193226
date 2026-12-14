"""Verify the same USB broker against a pseudo-terminal, using its production position encoder."""
import json
import os
from pathlib import Path
import pty
import select
import struct
import sys
import time

root=Path(sys.argv[1])
sys.path.insert(0,str(root))
from pika_usb17 import PikaUsb17
from pika17_guard.boundary import width

master,slave=pty.openpty()
link=None
try:
    link=PikaUsb17(os.ttyname(slave))
    link.read()
    assert not select.select([master],[],[],.06)[0]
    results={}
    for goal in (55,12,50,15,60,70,30):
        link.move(goal)
        wire=bytearray()
        while len(wire)<7:
            assert select.select([master],[],[],1)[0]
            wire.extend(os.read(master,7-len(wire)))
        opcode,rad,term=struct.unpack("<Bf2s",wire)
        assert opcode==0x17 and term==b"\r\n" and abs(width(rad)-goal)<.02
        if goal in (15,30,70):
            assert wire.hex()=={15:"17928bac3e0d0a",30:"1787b41b3f0d0a",70:"17f2d39b3f0d0a"}[goal]
        results[goal]=dict(hex=wire.hex(),width_mm=round(width(rad),5))
    assert not select.select([master],[],[],.04)[0]
    print(json.dumps(dict(readonly_writes=0,packets=results)))
finally:
    if link:link.close()
    os.close(slave)
    os.close(master)
