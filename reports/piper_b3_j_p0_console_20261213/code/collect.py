"""Check installed artifacts, live preview archive and the idle UI selection."""
import hashlib
import json
from pathlib import Path
from datetime import datetime
from statistics import median
from prepare import read,digest,NEW


def audit(station, work):
    table=read(station/'profiles.json')
    previous=read(work/'before/profiles.json')
    assert {k:v for k,v in table.items() if k!=NEW}==previous
    installed=read(work/'installed.json')
    setup=read(work/'setup.json')
    assert installed["unchanged"]==14 and installed["total"]==len(table)
    assert digest(station/'profiles.json')==setup['after']
    assert digest(station/'runner.py')==setup['runner']
    assert digest(station/'b3_state5_policy.py')==setup['adapter']
    assert digest(station.parent/table[NEW]['checkpoint'])==table[NEW]['sha256']==setup['sha256']
    p=station/f'verified-{NEW}.json'
    assert digest(p)==installed['verified']
    v=read(p)
    assert v['profile']==NEW and v['sha256']==setup['sha256']
    assert v['field'][0]['closed_tail']==93 and v['field'][0]['reopens']==0
    assert sum(x['windows'] for x in v['windows'])==1478
    assert sum(x['action_blocks'] for x in v['windows'])==192
    assert sum(v['classes'])==216*8
    m=read(work/'mock.json')['J']
    assert not m['preview_writes'] and not m['can_gripper_targets']
    ui=json.loads((work/'idle.log').read_text().splitlines()[0])
    assert ui['shown'] and ui['mode']=='idle' and ui['selected']==NEW
    live=read(work/'live.json')
    log=station.parent/'policy_runs'/live.pop('log')
    inputs=log.with_suffix('')/'inputs.jsonl'
    events=[json.loads(line) for line in log.read_bytes().splitlines()]
    assert events[0]['event']=='preview' and events[0]['task']==NEW
    assert events[-1]['outcome']=='preview' and live['closed_as_preview']
    assert not any(e.get('sent') or e.get('sent_ids') or e.get('pika_write_sent')
                   or e['event'] in ('start','start_clicked','start_confirmed') for e in events)
    assert live['tx']==live['usb_position_writes']==live['exec_events']==0
    assert live['transport']['opcode']=='0x17'
    assert [live['binary'][k] for k in ['close_mm','midpoint_mm','open_mm']]==[30,50.,70]
    live['last_status_code']=live.pop('status')[-1].split('0x')[-1][:16]
    rows=[json.loads(line) for line in inputs.read_bytes().splitlines()]
    assert all(row['mode_at_query']=='preview' for row in rows)
    full=[x for x in rows if x['plan']['ready']]
    assert len(full)==live['full_predictions']==live['verified_windows']>0
    past=[]
    starts=0
    for r in full:
        z=r['plan']
        assert len(r['window'])==len(z['state_rows'])==8
        assert not z['missing_state_indices']
        if z['recomputed']:
            starts+=1
            if z['solve_reason']!='horizon':
                past=[]
            ref=[2*sum(past[-n:])/n for n in (1,8,24,48)]
        assert z['prior_steps']==min(len(past),48) and ref==z['prior_close_features']
        close=z['jaw_intent'] in ('CLOSE','HOLD')
        assert r['p'][-1]==(30 if close else 70)
        past.append(close)
    assert starts==live['replans']
    live.update(read_only_log_sha256=digest(log),inputs_sha256=digest(inputs),prior_checked=len(full))
    code={s.name:digest(s) for s in work.glob('*.py')}
    return dict(at=datetime.now().astimezone().isoformat(timespec='seconds'),setup=setup,
                installed=installed,offline=v,ui=ui,live=live,mock=m,code=code)
