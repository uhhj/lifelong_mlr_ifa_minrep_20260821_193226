"""Exercise the bench reader on the archived corrupt field and synthetic failure branches."""
import argparse
import json
import struct
import sys
from pathlib import Path

from read_wire import packets


def check(directory, code):
    sys.path.insert(0,str(code.resolve()))
    from strict_transport import Boundary, OFF, ON, motor_events
    received=[]
    data=bytearray()
    writes=[]
    for t,p in packets(directory/"wire.pcap"):
        if p[8:11]==b"S\x03\x02":
            writes.append((t,p[64:]))
        elif p[8:11]==b"C\x03\x82" and len(p)>64:
            data.extend(p[64:])
            for obj in motor_events(data):
                received.append((t,obj))
    off=next(t for t,p in writes if p==OFF)
    history=[(t,v) for t,v in received if off-24_000_000<t<off+6_000_000]
    index=next(i for i,(t,v) in enumerate(history) if v is None)
    before,bad,after=history[index-1:index+2]
    assert before[1] and bad[1] is None and after[1] and after[0]-bad[0]<25_000_000
    base=before[1]
    position=next(p for t,p in reversed(writes) if p[0]==23)
    t=[0.]
    def evaluate(mode):
        tx=[]
        log=[]
        g=Boundary(tx.append,lambda e,**kw: log.append(e),lambda:t[0])
        t[0]=0
        idle=json.loads(json.dumps(base))
        idle["motorstatus"]["Status"]="0x00"
        g.accept(idle)
        g.command(ON)
        g.accept(base)
        g.command(position)
        if mode=="corrupt":
            t[0]=(bad[0]-before[0])/1e9
            g.accept(None)
            g.command(position)
            assert tx==[ON,position] and "strict_withheld" in log
            t[0]=(after[0]-before[0])/1e9
            g.accept(after[1])
            assert not g.fault and "strict_hold_end" in log and tx==[ON,position]
        elif mode in ("timeout","two_invalid"):
            t[0]=.002
            g.accept(None)
            if mode=="timeout":
                t[0]=.026
                g.tick()
            else:
                g.accept(None)
        else:
            sample=json.loads(json.dumps(base))
            if mode=="true_zero": sample["motor"]["Position"]=0
            if mode=="reverse": sample["motor"]["Speed"]=.55
            g.accept(sample)
        if mode!="corrupt":
            g.command(position)
            assert tx==[ON,position,OFF] and g.fault
        return dict(forwarded=[p[0] for p in tx],reason=g.fault,events=log)
    return dict(bad_to_valid_ms=(after[0]-bad[0])/1e6,
                cases={mode:evaluate(mode) for mode in ("corrupt","true_zero","reverse","timeout","two_invalid")})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("code",type=Path)
    a=p.parse_args()
    print(json.dumps(check(a.directory,a.code),indent=2))
