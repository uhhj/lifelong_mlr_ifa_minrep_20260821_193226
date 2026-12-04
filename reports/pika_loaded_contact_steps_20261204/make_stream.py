"""Export private USB payload timing for device-free replay."""
from pathlib import Path
import json
import sys
root,reports,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(reports/"piper_pika_three_way_20261204"))
from compare import collect,packets
writes,frames,_=collect(root/"wire.pcap")
on=next(w.t for w in writes if w.raw[0]==11)
off=next(w.t for w in writes if w.raw[0]==10)
stream=[[t-on,p[64:].hex()] for t,p in packets(root/"wire.pcap") if p[8:11]==b"C\x03\x82" and len(p)>64 and on-1_500_000_000<=t<off+350_000_000]
out.write_text(json.dumps(dict(stream=stream,off=off-on)))
