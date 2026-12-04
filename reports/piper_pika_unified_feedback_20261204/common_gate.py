from pathlib import Path
p=Path("common.py")
s=p.read_text()
a=s.index('    if b.kind == "live":',s.index('def event('));z=s.index('    msg = b.Gripper()',a)
s=s[:a]+'''    until=time.monotonic()+.025
    while True:
        if (ROOT/"guard_stop").exists():
            raise RuntimeError("independent guard stopped")
        try:
            age=time.time()-(ROOT/"guard_ready").stat().st_mtime
        except FileNotFoundError:
            age=1
        if 0<=age<.025:break
        if time.monotonic()>=until:raise RuntimeError("no trusted feedback before requested write")
        time.sleep(.0005)
'''+s[z:]
p.write_text(s)
