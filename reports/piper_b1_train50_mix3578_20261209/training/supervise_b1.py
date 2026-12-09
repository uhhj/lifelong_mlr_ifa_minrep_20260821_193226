"""Run sequentially after source preprocessing, keeping one log per requested stage."""
from datetime import datetime, timezone
from pathlib import Path
import subprocess, sys, time, json

def completed(path):
    if not path.exists():return False
    for line in reversed(path.read_text(errors='replace').splitlines()):
        try:
            if json.loads(line).get('completed')=='data':return True
        except (ValueError,AttributeError):pass
    return False

def main(rec,run):
    while not completed(run/'data.log'):
        if 'Traceback (most recent call last)' in (run/'data.log').read_text(errors='replace'):
            raise RuntimeError('source preprocessing failed')
        time.sleep(2)
    for name in ('train','eval'):
        with (run/(name+'_pipeline.log')).open('a',buffering=1) as log:
            print(json.dumps(dict(invoked=name,at_utc=datetime.now(timezone.utc).isoformat())),file=log)
            subprocess.run([sys.executable,'-B',str(run/'code/launch_b1.py'),str(rec),str(run),name],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    print('completed train and offline evaluation',flush=True)

if __name__=='__main__':main(*map(Path,sys.argv[1:3]))
