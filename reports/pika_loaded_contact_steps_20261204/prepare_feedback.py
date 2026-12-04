"""Patch the reviewed bench sources. No USB/CAN access."""
import sys
from pathlib import Path

folder, original_watch = map(Path, sys.argv[1:])
def replace_once(src, before, after):
    assert src.count(before)==1, before
    return src.replace(before,after)
s=original_watch.read_text()
a=s.index("def fail(reason):")
b=s.index("try:\n    with ExitStack()",a)
s=s[:a]+'''from can_alarm import inspect, latch
def power_off():
    fd=os.open("/dev/ttyUSB0",os.O_WRONLY|os.O_NOCTTY|os.O_NONBLOCK)
    try:assert os.write(fd,OFF)==len(OFF)
    finally:os.close(fd)
def stop_before_camera_cleanup(exc_type,exc,tb):
    if exc is not None:
        latch(root,exc,power_off)
stopping_handler_installed=False
'''+s[b:]
s=replace_once(s,"        while not (root/",'''        clean.push(stop_before_camera_cleanup)
        stopping_handler_installed=True
        while not (root/''')
a=s.index("                    try:code,n,b="); b=s.index("                    seen[code]",a)
s=s[:a]+'''                    try:raw=s.recv(16)
                    except BlockingIOError:break
                    code=inspect(raw,time.time_ns(),time.monotonic_ns())
'''+s[b:]
s=replace_once(s,"    fail(str(e));raise","    if not stopping_handler_installed:latch(root,e,power_off)\n    raise")
(folder/"fixture_watch.py").write_text(s,encoding="utf-8",newline="\n")
path=folder/"wire_guard.py"
s=path.read_text()
s=replace_once(s,"last_off=False\n\n","last_off=False\nlast_temperature=None\n\n")
s=replace_once(s,"global enabled_count,speed_count,last_off","global enabled_count,speed_count,last_off,last_temperature")
s=replace_once(s,'                if ok and guard.enabled and abs(obj["motor"]["Current"])>=1000:',
'''                if ok:
                    last_temperature=max(obj["motorstatus"]["DriverTemp"],obj["motorstatus"]["MotorTemp"])
                if ok and guard.enabled and last_temperature>55:
                    guard.stop("motor or driver temperature exceeded 55 C")
                if ok and guard.enabled and abs(obj["motor"]["Current"])>=1000:''')
s=replace_once(s,"        if enabled_count==0:",'''        if last_temperature is None or last_temperature>55:
            guard.stop("fresh motor and driver temperatures within 55 C required")
            return
        if enabled_count==0:''')
(folder/"wire_guard_thermal.py").write_text(s,encoding="utf-8",newline="\n")
