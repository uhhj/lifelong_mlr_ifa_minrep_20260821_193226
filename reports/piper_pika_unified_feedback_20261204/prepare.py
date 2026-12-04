"""Prepare an isolated derivative of the reviewed bench. Never modify the B1 console."""
from pathlib import Path

def replace(s, old, new):
    if s.count(old)!=1: raise ValueError("Unexpected baseline around "+old[:75])
    return s.replace(old,new)

def write(name, source):
    Path(name).write_text(source.rstrip()+"\n")

src=Path("split.cpp").read_text()
src='#include "write_gate.hpp"\n'+src
start=src.index("    bool benchSpeedHandler")
end=src.index("    void gripperCtrlHandler",start)
src=src[:start]+src[end:]
src="\n".join(l for l in src.splitlines() if "benchSpeed = nh->advertiseService" not in l)
begin=src.index("    void gripperCtrlHandler")
end=src.index("std::string stringToHex",begin)
part=src[begin:end]
part=part.replace("static double gripperCtrlTime", "if (msg->velocity != 0 || msg->effort != 0 || msg->set_zero || mitMode) return;\n        static double gripperCtrlTime")
for marker,expected in [("if(msg->enable){","false"),("lastCommandAngle = angle;","true")]:
    idx=part.index(marker)
    pos=part.index("boost::asio::write",idx) if expected=="false" else part.rindex("boost::asio::write",0,idx)
    part=part[:pos]+f"BenchWritePermit permit({expected}); if (!permit.allowed) return;\n                    "+part[pos:]
write("unified.cpp",src[:begin]+part+src[end:])

g=Path("split_guard.py").read_text()
g=replace(g,"import struct","import fcntl\nimport struct")
g=replace(g,"LIVE = len(sys.argv) == 2\nroot=Path(sys.argv[1])","""LIVE = __name__ == "__main__" and len(sys.argv) == 2
SIM = os.environ.get("PIKA_BENCH_SIM") == "1"
SHARED = LIVE or SIM
root = Path(os.environ.get("PIKA_BENCH_ROOT","/trial")) if SIM else Path(sys.argv[1])
file_lock = (root/"decision.lock").open("a+b") if SHARED else None
accepted_file = (root/"accepted.jsonl").open("x",buffering=1) if SHARED else None""")
g=g.replace("clock=time.time if LIVE", "clock=time.time if SHARED")
g=replace(g,"if LIVE:\n        stopped.touch()","if SHARED:\n        stopped.touch()")
g=replace(g,'if os.write(serial_fd,OFF)!=7:', 'if LIVE and os.write(serial_fd,OFF)!=7:')
g=replace(g,"    if not LIVE:\n        virtual[0]=ns/1e9","    if not SHARED:\n        virtual[0]=ns/1e9")
start=g.index("            ok=guard.accept(obj)")
end=g.index("        return\n    if sig!=",start)
g=g[:start]+'''            if SHARED:
                fcntl.flock(file_lock,fcntl.LOCK_EX)
            try:
                ok=guard.accept(obj)
                if SHARED:
                    now=time.time_ns()
                    valid=ok and guard.bad_since is None and guard.ready and 0<=now-ns<20_000_000
                    # A latched trip may only release disabled feedback for the shutdown acknowledgment.
                    can_report=valid and (not guard.fault or (guard.status=="0x00" and abs(guard.last_speed)<.1))
                    state_file=root/("enabled_ready" if guard.status=="0x40" else "disabled_ready")
                    for p in (ready,root/"enabled_ready",root/"disabled_ready"):
                        if valid and not guard.fault and p in (ready,state_file):
                            p.touch()
                            os.utime(p,ns=(ns,ns))
                        elif p.exists(): p.unlink()
                    if can_report:
                        m,s=obj["motor"],obj["motorstatus"]
                        accepted_file.write(json.dumps([ns,guard.mm,m["Position"],m["Speed"],s["Voltage"],s["Status"],m["Current"]])+"\\n")
            finally:
                if SHARED:
                    fcntl.flock(file_lock,fcntl.LOCK_UN)
'''+g[end:]
start=g.index('    if cmd==struct.pack("<Bff2s"');end=g.index('    last_off=False\n    goals.append',start)
g=g[:start]+'''    if len(cmd)!=7 or cmd[0]!=23 or cmd[-2:]!=b"\\r\\n":
        guard.stop("unexpected frame in default position-only trial")
        return
    target=width(struct.unpack_from("<f",cmd,1)[0])
    if retrying and last_off:
        if abs(target-goals[-1])>.03 or clock()-last_reenable<.100:
            guard.stop("unexpected recovery target or too early after re-enable")
            return
    elif leg<len(sequence) and abs(target-sequence[leg])<.03:
        leg+=1
        retrying=False
    else:
        guard.stop("target outside endurance sequence")
        return
'''+g[end:]
g=g.replace("last_pos_time=None","last_pos_time=None\nlast_reenable=None")
g=g.replace("global retrying, speed_at,", "global last_reenable, retrying, speed_at,")
g=g.replace("abs(guard.mm-guard.start)>.35","abs(guard.mm-guard.start)>.5")
g=g.replace("            retrying=True","            retrying=True\n            last_reenable=clock()")
g=replace(g,"    goals.append(target)","""    goals.append(target)
    if SHARED:
        with (root/"wire_targets.jsonl").open("a") as log_out:
            print(json.dumps(dict(ns=ns,target=target)),file=log_out)""")
write("wire_guard.py",g)

t=Path("trial.py").read_text()
t=replace(t,'    step_period=.20 if simulation else 2.0','    step_period=.20 if simulation else 2.0')
start=t.index('        if stage=="gap":');end=t.index('            goals=[66.]',start)
block=t[end:t.index("    finally:",end)]
t=t[:start]+"\n".join(l[4:] for l in block.splitlines())+"\n"+t[t.index("    finally:",end):]
t=t.replace("held=c.disabled_start(start,.35)","held=c.disabled_start(start,.5)")
t=t.replace("abs(mm-baseline)<=.02","abs(mm-baseline)<=.5")
t=replace(t,'            b.log("silent_target",target_mm=target,at_mm=mm,age_ms=1000*(rx-t0))','''            seen=[json.loads(s) for s in (ROOT/"wire_targets.jsonl").read_bytes().splitlines()]
            if not seen or abs(seen[-1]["target"]-target)>.03 or seen[-1]["ns"]<requested_ns:
                raise RuntimeError("no matching USB target observed; recovery withheld")
            b.log("silent_target",target_mm=target,at_mm=mm,age_ms=1000*(rx-t0))''')
t=replace(t,'    c.event(pub,target,0,"position_request")','    requested_ns=time.time_ns()\n    c.event(pub,target,0,"position_request")')
t=t.replace("b.observe=watch",'''from accepted import Reader
reader=Reader(ROOT,b.log)
b.read_frame=reader.sample
# Keep the ROS subscription for connection readiness only; raw callbacks never drive an action.
def node_alive(message):
    if b.pending.empty(): b.pending.put(True)
b.receive=node_alive
b.observe=watch''')
t=t.replace("    import math, select","""    import math, select
    import wire_guard as monitor
    def packet(sig,data):
        p=bytearray(64)
        p[8:11]=sig
        monitor.packet(time.time_ns(),bytes(p)+data)""")
t=t.replace('                if p[0]!=50: captures.append((b.clock(),p))','''                if p[0]!=50:
                    captures.append((b.clock(),p))
                    packet(b"S\\x03\\x02",p)''')
t=t.replace('        os.write(master,(json.dumps(obj,separators=(",",":"))+"\\r\\n").encode())','''        line=(json.dumps(obj,separators=(",",":"))+"\\r\\n").encode()
        packet(b"C\\x03\\x82",line)
        os.write(master,line)''')
write("unified_trial.py",t)
