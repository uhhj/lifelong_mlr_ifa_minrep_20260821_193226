"""Recheck the installed release and its no-motion preview using local archives."""
import sys,json,math
from datetime import datetime,timedelta,timezone
from pathlib import Path
from build import sha,read,save,KEY,OLD,REPORT,CHANGED,ROOT

def rows(f):return [json.loads(x) for x in f.read_bytes().splitlines() if x.strip()]
def audit(station):
    b=read(ROOT/'baseline.json')
    i=read(ROOT/'installed.json')
    v=read(ROOT/'installed_gpu.json')
    assert v==read(station/REPORT)==read(ROOT/'verified.json')
    assert sha(station/REPORT)==i['report']
    assert all(sha(station/n)==v for n,v in b['candidate'].items())
    assert all(sha(ROOT/'backup'/n)==h for n,h in b['old'].items())
    live=read(station/'profiles.json')
    base=read(ROOT/'backup/profiles.json')
    assert live=={**base,KEY:dict(base[OLD],version=i['version'],gripper_close_mm=5,retry_reference_close_mm=15)}
    assert live[KEY]['gripper_open_mm']==55 and live[KEY]['gripper_transport']=='pika_usb17'
    gui=rows(ROOT/'window.log')[0]
    assert gui['shown'] and gui['mode']=='idle' and gui['selected']==KEY
    assert gui['options'][-1]['preview_enabled']
    p=read(ROOT/'preview.json')
    log=station.parent/'policy_runs'/p.pop('log')
    events=rows(log)
    assert events[0]['policy']==live[KEY] and events[-1]['outcome']=='preview'
    assert not any(x.get('sent_ids') or x.get('active') or x.get('pika_write_sent') or x.get('sent') for x in events)
    assert p['usb_position_writes']==p['exec_events']==0 and p['closed_as_preview']
    p.update(status=p['status'][-1:],log_sha=sha(log))
    inputs=log.with_suffix('')/'inputs.jsonl'
    if inputs.exists():
        frames=[x for x in rows(inputs) if x['plan']['ready']]
        assert len(frames)==p['verified_windows']
        assert all(x['mode_at_query']=='preview' and len(x['window'])==8 for x in frames)
        for k in ('external','wrist'):
            assert all(y['cameras'][k]['sequence']-z['cameras'][k]['sequence']==1 for x in frames
                       for z,y in zip(x['window'],x['window'][1:]))
        p.update(inputs_sha=sha(inputs),paired_contiguous=True)
        if frames:
            p.update(first_intent=frames[0]['plan']['jaw_intent'],
                  observed_mm=[round(g(x['q'][6] for x in frames),3) for g in (min,max)])
    save(ROOT/'evidence.json',dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
       install=i,verified=v,ui=gui,manual=read(ROOT/'switch.json'),preview=p,
       scripts={n:sha(ROOT/n) for n in ['audit.py','build.py','install.py','verify.py','preview.py','idle.py']}))
if __name__=='__main__':audit(Path(sys.argv[1]))
