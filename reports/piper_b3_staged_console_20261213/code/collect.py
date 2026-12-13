"""Recompute evidence from the two preview logs, installation and offline checks."""
import json
from datetime import datetime
from prepare import KEYS,read,digest


def audit(station, work):
    table=read(station/'profiles.json')
    previous=read(work/'before/profiles.json')
    assert {k:v for k,v in table.items() if k not in KEYS.values()}==previous
    installed=read(work/'installed.json')
    setup=read(work/'setup.json')
    assert installed["unchanged"]==len(previous)==15 and installed["total"]==len(table)==17
    assert digest(station/'profiles.json')==setup['after']
    assert digest(station/'runner.py')==setup['runner']
    assert digest(station/'b3_state5_policy.py')==setup['adapter']==digest(work/'b3_state5_policy.py')
    ui=json.loads((work/'idle.log').read_text().splitlines()[0])
    assert ui['shown'] and ui['mode']=='idle' and ui['selected']==KEYS['OBS']
    assert {x['version'] for x in ui['options'] if x['preview_enabled']}=={table[k]['version'] for k in KEYS.values()}
    variants={}
    for variant,key in KEYS.items():
        item=table[key]
        stage=item['staged']
        assert stage['variant']==variant
        for entry in (item,stage['front'],stage['post']):
            assert digest(station.parent/entry['checkpoint'])==entry['sha256']
        assert stage['front']['sha256']==setup['front']
        assert stage['post']['sha256']==setup['base_post']
        assert item['sha256']==setup['entries'][variant]['sha256']
        p=station/f'verified-{key}.json'
        assert digest(p)==installed['verified'][p.name]
        v=read(p)
        assert v['profile']==key and v['sha256']==item['sha256']
        assert v['field'][0]['first']==93 and v['field'][0]['transfer']==96 and v['field'][0]['reopens']==0
        assert sum(x['windows'] for x in v['windows'])==1478
        assert sum(x['front']+x['post'] for x in v['windows'])==192
        assert sum(x['blocks'] for x in v['field'])==75
        assert sum(v['classes'])==267*8
        m=read(work/'mock.json')[variant]
        assert not m['preview_writes'] and not m['can_gripper_targets'] and m['mock_switches']==[70,30,70]
        live=read(work/f'live_{variant}.json')
        log=station.parent/'policy_runs'/live.pop('log')
        inputs=log.with_suffix('')/'inputs.jsonl'
        events=[json.loads(line) for line in log.read_bytes().splitlines()]
        assert events[0]['event']=='preview' and events[0]['task']==key
        assert events[-1]['outcome']=='preview' and live['closed_as_preview']
        assert not any(e.get('sent') or e.get('sent_ids') or e.get('pika_write_sent')
                       or e['event'] in ('start','start_clicked','start_confirmed') for e in events)
        assert live['tx']==live['usb_position_writes']==live['exec_events']==0 and live['rx']>0
        assert live['transport']['opcode']=='0x17'
        assert [live['binary'][k] for k in ['close_mm','midpoint_mm','open_mm']]==[30,50.,70]
        status=live.pop('status')[-1]
        live['last_status_code']=status.split('0x')[-1][:16]
        live['slave_not_ready']='从臂未就绪' in status
        rows=[json.loads(line) for line in inputs.read_bytes().splitlines()]
        assert all(row['mode_at_query']=='preview' for row in rows)
        full=[x for x in rows if x['plan']['ready']]
        assert len(full)==live['full_predictions']==live['verified_windows']>0
        past=[]
        starts=post_steps=0
        for r in full:
            z=r['plan']
            assert len(r['window'])==len(z['state_rows'])==8
            assert not z['missing_state_indices']
            if z['recomputed']:
                starts+=1
                if z['solve_reason']!='horizon':
                    past=[]
                post=any(past)
                ref=[2*sum(past[-n:])/n for n in (1,8,24,48)] if post else [0.]*4
            assert z['policy_stage']==('post' if post else 'J35')
            assert z['prior_steps']==min(len(past),48) and ref==z['prior_close_features']
            close=z['jaw_intent'] in ('CLOSE','HOLD')
            assert r['p'][-1]==(30 if close else 70)
            past.append(close)
            post_steps+=int(post)
        assert starts==live['replans']
        live.update(read_only_log_sha256=digest(log),inputs_sha256=digest(inputs),
                    prior_checked=len(full),post_steps=post_steps)
        variants[variant]=dict(live=live,mock=m,offline=v)
    code={s.name:digest(s) for s in work.glob('*.py')}
    return dict(at=datetime.now().astimezone().isoformat(timespec='seconds'),setup=setup,
                installed=installed,ui=ui,variants=variants,code=code)
