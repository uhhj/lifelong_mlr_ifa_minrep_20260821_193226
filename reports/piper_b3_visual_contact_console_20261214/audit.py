"""Read-only verification of the installed files and the completed preview."""
from pathlib import Path
import sys,json,math
from datetime import datetime,timedelta,timezone
from install import KEY,REPORT,PKG,sha,read,save

def rows(p):return [json.loads(s) for s in p.read_bytes().splitlines() if s.strip()]
def audit(station,out):
    inst=read(out/'installed.json')
    prev=read(out/'preview.json')
    before=read(out/'backup/profiles.json')
    profiles=read(station/'profiles.json')
    assert profiles=={**before,KEY:profiles[KEY]} and len(profiles)==len(before)+1
    assert all(sha(out/'backup'/n)==v for n,v in inst['old'].items())
    assert all(sha(station/n)==h for n,h in read(out.parent/'stage_manifest.json')['candidate'].items())
    assert sha(station/REPORT)==inst['report']
    gui=rows(out/'window.log')[0]
    assert gui['mode']=='idle' and gui['shown'] and gui['selected']==KEY
    assert gui['options'][-1]['preview_enabled']
    gpu=read(out/'gpu.json')
    assert gpu['matches'] and gpu['steps']==1373 and gpu['scheduled']==1478
    log=station.parent/'policy_runs'/prev.pop('log')
    events=rows(log)
    f=log.with_suffix('')/'inputs.jsonl'
    windows=[x for x in rows(f) if x['plan']['ready']]
    assert len(windows)==prev['verified_windows'] and windows
    assert events[0]['policy']==profiles[KEY] and events[-1]['outcome']=='preview'
    assert not any(r.get('sent') or r.get('active') or r.get('sent_ids') or r.get('pika_write_sent') for r in events)
    assert prev['tx']==0 and prev['usb_position_writes']==0 and prev['exec_events']==0
    assert prev['wrist_blocks']>0 and prev['corrected_blocks']==0
    assert all(x['mode_at_query']=='preview' and len(x['window'])==8 for x in windows)
    for role in ['external','wrist']:
        assert all(b['cameras'][role]['sequence']==a['cameras'][role]['sequence']+1 for x in windows
                   for a,b in zip(x['window'],x['window'][1:]))
    prev.update(log_sha=sha(log),inputs_sha=sha(f),contiguous_pairs=True,first_intent=windows[0]['plan']['jaw_intent'],
                feedback_mm=[round(fn(x['q'][6] for x in windows),3) for fn in (min,max)],status=prev['status'][-1:])
    reference=[dict(time=q['start'],steps=q['n'],goals=q['goals'],retry=q['retry'],post_max=q['post_max'])
               for q in read(out/'replay.json')]
    assert all(x['goals'][0]==[1,55] for x in reference)
    result=dict(timestamp=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        install=inst,ui=gui,gpu=gpu,preview=prev,field=reference,
        scripts={n:sha(out/n) for n in ['install.py','idle.py','preview.py','probe_installed.py','audit.py']})
    save(out/'evidence.json',result)
if __name__=='__main__':audit(Path(sys.argv[1]),Path(__file__).resolve().parent)
