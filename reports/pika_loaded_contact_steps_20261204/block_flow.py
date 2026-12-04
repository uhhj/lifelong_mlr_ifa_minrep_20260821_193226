"""One guarded contact-setting trial or five repetitions at the accepted opening."""
import json
import statistics
import time

def run(pub, api):
    c,b=api.c,api.b
    initial=c.disabled_start(api.cfg["start_mm"],.65)
    goal=api.cfg["close_mm"]
    cycles=api.cfg["cycles"]
    if goal not in (41.,38.,37.5,37.,36.5) or cycles not in (1,5):
        raise ValueError("unreviewed contact sequence")
    targets=api.ROOT/"wire_targets.jsonl"
    last_sent_ns=None

    def send(target):
        nonlocal last_sent_ns
        t=time.time_ns()
        if last_sent_ns is not None and t-last_sent_ns<2_000_000_000:
            raise RuntimeError("sparse-write interval too short")
        c.event(pub,target,0,"position_request")
        until=b.clock()+.15
        while b.clock()<until:
            if targets.exists():
                for line in reversed(targets.read_bytes().splitlines()):
                    if not line.endswith(b"}"):continue
                    row=json.loads(line)
                    if row["ns"]>=t and abs(row["target"]-target)<.03:
                        last_sent_ns=row["ns"]
                        return last_sent_ns
                    break
            api.drive_frame(until)
        raise RuntimeError("wire confirmation missing")

    try:
        api.enable_at_rest(pub,initial)
        for number in range(1,cycles+1):
            b.log("block_cycle",cycle=number,target=goal)
            sent=send(goal)
            stable=[]
            samples=[]
            onset=None
            deadline=b.clock()+4.
            while True:
                _,m,w=api.drive_frame(b.clock()+.08)
                ns=m.header.stamp.to_nsec()
                if ns<sent:continue
                if abs(m.effort)>=1000:raise RuntimeError("configured 1 A current threshold")
                if onset is None:
                    if b.clock()>deadline:raise RuntimeError("no stable contact-region width")
                    if not goal-.65<=w<=max(41.,goal+.65) or abs(m.velocity)>.10:
                        stable.clear();continue
                    stable.append((ns,w))
                    if max(x[1] for x in stable)-min(x[1] for x in stable)>.35:
                        stable=[stable[-1]]
                    if ns-stable[0][0]<200_000_000:continue
                    onset=ns
                    reference=statistics.median(x[1] for x in stable)
                    b.log("hold_start",cycle=number,source_ns=ns,plateau_mm=reference)
                if abs(w-reference)>.75 or abs(m.velocity)>.20:
                    raise RuntimeError("jaw moved during hold")
                samples.append((ns,w,m.effort))
                if ns-onset>=8_000_000_000:break
            b.log("block_hold_pass",cycle=number,seconds=(ns-onset)/1e9,
                  start_ns=onset,end_ns=ns,samples=len(samples),
                  width_range=[min(s[1] for s in samples),max(s[1] for s in samples)],
                  abs_current_median=statistics.median(abs(s[2]) for s in samples))
            base=w;release=send(66.);first=None;stable_since=None
            until=b.clock()+6
            while b.clock()<until:
                _,m,w=api.drive_frame(min(until,b.clock()+.08))
                ns=m.header.stamp.to_nsec()
                if ns<release:continue
                if first is None and w-base>=1:first=(ns-release)/1e6
                if abs(w-66.)<=1 and abs(m.velocity)<.1:
                    if stable_since is None:stable_since=ns
                    if ns-stable_since>=100_000_000 and ns-release>=2_000_000_000:break
                else:stable_since=None
            else:raise RuntimeError("release did not settle")
            if first is None:raise RuntimeError("no release motion")
            b.log("block_release",cycle=number,first_1mm_ms=first,settled_mm=w,source_ns=ns)
        b.log("block_completed",cycles=cycles)
    finally:
        if not b.shutdown_check():raise RuntimeError("disabled status not confirmed")
