"""Upgrade only the stopped, isolated fixture. Run without a connected process."""
from pathlib import Path
import hashlib

def change(path, old, new):
    f=Path(path)
    s=f.read_text()
    assert s.count(old)==1, (path,old)
    f.write_text(s.replace(old,new))

change("wire_guard.py",'if ok and guard.enabled and abs(obj["motor"]["Current"])>=1000:',
       '''if (ok and guard.enabled and abs(obj["motor"]["Current"])>=1000
                        and (guard.status=="0x40" or obj["motorstatus"]["BusCurrent"]!=0
                             or obj["motor"]["Speed"]!=0)):
                    # A stationary disabled frame can retain the previous operation's phase current.''')
change("wire_guard.py",'last_temperature=None\n','''last_temperature=None
pending_off = None
seen_active = False
corrected_off = False
''')
change("wire_guard.py",'global enabled_count,speed_count,last_off,last_temperature',
       'global enabled_count,speed_count,last_off,last_temperature,pending_off,seen_active,corrected_off')
change("wire_guard.py",'                if ok:\n                    last_temperature', '''                if ok and guard.status=="0x40":
                    if pending_off is not None and not corrected_off and (not seen_active or ns-pending_off>=180_000_000):
                        corrected_off=True
                        log("enabled_after_stop",source_ns=ns)
                        disable(OFF)
                    seen_active=True
                if ok:
                    last_temperature''')
change("wire_guard.py",'    if cmd==OFF:\n        guard.enabled=False','''    if cmd==OFF:
        if pending_off is None:
            pending_off=ns
        guard.enabled=False''')
change("wire_guard.py",'        enabled_count+=1','''        pending_off=None
        corrected_off=False
        seen_active=False
        enabled_count+=1''')
change("host_unified.sh",'    touch watch_end','''    if test -f motion_phase_entered && test -s live.jsonl && grep -q '"enable_request"' live.jsonl; then
        python3 -B "$root/stop_confirmation.py" off_verification.json || rc=72
    fi
    touch watch_end''')
# A stationary five-frame burst may still predate the board's pending enable.
change("official_observer.py",'if confirmed>=5:', 'if confirmed>=5 and time.time_ns()-cut >= 500_000_000:')
# Guard may suppress enabled reports once stopped. Old disabled reports must not
# establish shutdown: require the newest source stamp to carry the elapsed time.
change("official_observer.py",'if confirmed>=5 and time.time_ns()-cut >= 500_000_000:',
       'if confirmed>=5 and m.header.stamp.to_nsec()-cut >= 500_000_000:')
f=Path("reviewed.sha")
keys=[s.split()[1] for s in f.read_text().splitlines()]+["stop_confirmation.py"]
f.write_text("".join(hashlib.sha256(Path(k).read_bytes()).hexdigest()+"  "+k+"\n" for k in keys))
