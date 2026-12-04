"""Instrument fresh ROS/raw acknowledgement agreement without relaxing motion guards."""
from pathlib import Path
import hashlib
p=Path("unified_trial.py")
s=p.read_text()
assert s.count("last_ros_enabled_ns=0")==1
s=s.replace("last_ros_enabled_ns=0",'''ros_latest=None
from collections import Counter
ros_status_counts=Counter()
''')
start=s.index("    until = b.clock()+.25",s.index("def enable_at_rest"))
end=s.index("\ndef speed_only",start)
s=s[:start]+'''    until = b.clock()+1.0
    # Stay at rest until two independently dated sources agree.
    while True:
        _,m,mm=drive_frame(b.clock()+.035)
        if abs(mm-start)>.45 or abs(m.velocity)>.20:
            raise RuntimeError("motion or offset while waiting for ROS acknowledgement")
        now=time.time_ns()
        latest=ros_latest
        if latest:
            stamp,receive,st,en,err=latest
            if (st=="0x40" and en and not err and since<stamp<=receive<=now
                    and now-stamp<25_000_000 and now-receive<25_000_000):
                b.log("driver_enable_observed",ros_stamp_ns=stamp,received_ns=receive,
                      source_ns=m.header.stamp.to_nsec(),counts=dict(ros_status_counts))
                return
        if b.clock()>=until:
            b.log("driver_enable_timeout",latest=latest,counts=dict(ros_status_counts))
            raise RuntimeError("ROS and raw feedback did not jointly confirm enabled at rest")
''' +s[end:]
a=s.index("    global last_ros_enabled_ns",s.index("def node_alive"))
z=s.index("    if b.pending.empty()",a)
s=s[:a]+'''    global ros_latest
    stamp=message.header.stamp.to_nsec()
    now=time.time_ns()
    ros_status_counts[str(message.status)]+=1
    prev=ros_latest
    ros_latest=(stamp,now,message.status,message.enable,message.error)
    if prev is None or prev[2:]!=ros_latest[2:]:
        b.log("driver_state",ros_stamp_ns=stamp,received_ns=now,status=message.status,
              enabled=message.enable,error=message.error)
'''+s[z:]
p.write_text(s)
f=Path("reviewed.sha")
keys=[s.split()[1] for s in f.read_text().splitlines()]
f.write_text("".join(hashlib.sha256(Path(k).read_bytes()).hexdigest()+"  "+k+"\n" for k in keys))
