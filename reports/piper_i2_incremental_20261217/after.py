"""Validate the experiment after normal completion. Do not restart a stopped trainer."""
import json,time,sys,subprocess
from pathlib import Path
d=Path(__file__).resolve().parent
pid=int((d/'run1.pid').read_text())
proc=Path('/proc')/str(pid)
start=(proc/'stat').read_text().split()[21] if proc.exists() else None
while not (d/'done.json').exists():
    if not proc.exists() or (proc/'stat').read_text().split()[21]!=start:
        if (d/'done.json').exists():break
        raise SystemExit('Stopped before completion. No automatic restart.')
    time.sleep(12)
subprocess.run([sys.executable,'-B','-u','audit.py','100'],cwd=d,check=True)
subprocess.run([sys.executable,'-B','-u','finish.py'],cwd=d,check=True)
