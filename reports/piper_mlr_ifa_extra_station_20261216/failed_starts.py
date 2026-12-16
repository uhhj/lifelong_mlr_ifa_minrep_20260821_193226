"""Summarise the failed preview starts without transferring device addresses or logs."""
import json, sys, hashlib
from pathlib import Path
from datetime import datetime, timezone, timedelta
def failures(panel):
    logs=panel.parent/'policy_runs'
    starts=logs/'.startup'
    result=[]
    for f in sorted(starts.glob('*.log')):
        ts=int(f.name.split('-')[0])/1e9
        clock=datetime.fromtimestamp(ts,tz=timezone(timedelta(hours=8)))
        if clock.strftime('%Y%m%d')!='20261216' or not 215430<=int(clock.strftime('%H%M%S'))<=215640:
            continue
        msg=f.read_text(errors='replace')
        if 'Device or resource busy' not in msg or 'Errno 16' not in msg:
            continue
        name='B1-native-roi74-six-20261204' if 'pika_binary_usb.py' in msg else 'B1-pure-ode74-20261202'
        at=clock.strftime('%H:%M:%S')
        paths=[x for seconds in (0,1,2) for x in logs.glob((clock+timedelta(seconds=seconds)).strftime('%Y%m%d_%H%M%S')+'_*_'+name) if x.is_dir()]
        assert len(paths)==1
        folder=paths[0]
        result.append(dict(profile=name,time=at,worker=folder.name[9:15],error='USB serial EBUSY (16)',
                           preview_image=(folder/'preview.jpg').exists(),
                           main_log=folder.with_suffix('.jsonl').exists(),
                           startup_sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    return result
if __name__=='__main__':
    print(json.dumps(failures(Path(sys.argv[1]))))
