"""Five empty-arm, block-in-jaws cycles through the physically acknowledged binary sender."""
from pathlib import Path
import json
import time
from binary17 import Binary17, OPEN_MM, CLOSE_MM
from block_checks import BlockHold

def run(pub, api):
    c,b=api.c,api.b
    initial=c.disabled_start(api.cfg["start_mm"],.65)
    toggle=Binary17()
    toggle.confirm_open_start(initial)
    targets=api.ROOT/"wire_targets.jsonl"

    def receive(deadline):
        rx,m,w=api.drive_frame(deadline)
        if abs(m.effort)>=1000:
            raise RuntimeError("measured motor current reached configured 1 A")
        return rx,m,w

    def send(proposal):
        t=time.time_ns()
        goal=toggle.next_target(proposal,t,trusted=True)
        if goal is None:raise RuntimeError("required transition not ready")
        c.event(pub,goal,0,"position_request")
        until=b.clock()+.15
        while b.clock()<until:
            records=[json.loads(l) for l in targets.read_bytes().splitlines() if l.endswith(b"}")] if targets.exists() else []
            if records and records[-1]["ns"]>=t and abs(records[-1]["target"]-goal)<.03:
                toggle.written(goal,records[-1]["ns"])
                return records[-1]["ns"]
            receive(until)
        raise RuntimeError("position not confirmed on physical USB; no recovery under load")

    try:
        api.enable_at_rest(pub,initial)
        for i in range(1,6):
            b.log("block_cycle",cycle=i)
            send(CLOSE_MM)
            hold=BlockHold()
            start=b.clock()
            while True:
                rx,m,w=receive(b.clock()+.08)
                if hold.started is None and rx-start>4.:
                    raise RuntimeError("no distinguishable stable wood contact within four seconds")
                if hold.sample(m.header.stamp.to_nsec()/1e9,w,m.velocity,m.effort):
                    break
            b.log("block_hold_pass",cycle=i,**hold.summary())
            base=w
            sent=send(OPEN_MM)
            first=None
            stable=None
            end=b.clock()+5.
            while b.clock()<end:
                rx,m,w=receive(min(end,b.clock()+.08))
                stamp=m.header.stamp.to_nsec()
                if stamp<sent:continue
                if first is None and w-base>=1:first=(stamp-sent)/1e6
                if abs(w-OPEN_MM)<=1 and abs(m.velocity)<.1:
                    if stable is None:stable=stamp
                    if stamp-stable>=100_000_000 and stamp-sent>=2_000_000_000:break
                else:stable=None
            else:raise RuntimeError("release did not reach the open range")
            if first is None:raise RuntimeError("no release motion observed")
            b.log("block_release",cycle=i,first_1mm_ms=first,settled_mm=w)
        b.log("block_completed",cycles=5)
    finally:
        if not b.shutdown_check():raise RuntimeError("final disabled status missing")
