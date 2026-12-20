"""Recompute the completed installation and archived replay evidence, with no device access."""
from stage import *
from install import verified
def audit(s):
    before=read(ROOT/'before.json')
    inst=read(ROOT/'installed.json')
    panel=read(ROOT/'menus_installed.json')
    assert panel==read(ROOT/'menus_stage.json')
    opened=json.loads((ROOT/'idle.log').read_text().splitlines()[0])
    assert opened['visible'] and all(opened[k]==v for k,v in panel.items())
    assert panel['selected']==ID and panel['mode']=='idle' and panel['verified'] and not panel['linked']
    assert panel['preview_available'] and not panel['hardware_commands']
    assert [z['id'] for z in panel['choices']]==[M7,E1,E100,REF,STEADY,SUSTAIN,ID]
    assert check_entry(s)==inst['count']==46 and inst['old_count']==45
    assert verified(s)==inst['changed'] and all_hash(s)=={**before,**inst['changed']}
    assert inst['old_registry']==before[REG]
    assert all(inst['backup'][k]==before[k]==digest(ROOT/'backup'/k) for k in (REG,RUN))
    assert set(inst['changed'])==set(FILES) and len(before)==199
    after=all_hash(s)
    assert all(after[n]==h for n,h in before.items() if n not in (REG,RUN))
    cfg=check_base(s)
    a=read(ROOT/'stage_preview.json')
    b=read(ROOT/'installed_preview.json')
    mock=read(ROOT/'mock_dispatch.json')
    r=read(BUNDLE/'archive_private.json')
    for v in [a,b]:
        assert v['profile']==ID and v['sha256']==EXPECT and v['step_file_sha']==HEAD
        assert v['source']==digest(ROOT/'validate.py') and v['hardware_commands']==0
        assert v['pipeline']==a['pipeline'] and v['duration']==30
        assert v['registry']==digest(s/REG) and v['decoded_mm']==a['decoded_mm']
        assert v['runner']==digest(s/RUN) and v['adapter']==digest(s/MODULE)
        assert v['n']==sum(x['n']for x in v['windows'])
        assert all(sum(x['counts'])==x['n']for x in v['windows'])
    assert a['n']==2161 and b['n']==3408
    oracle=read(ROOT/'oracle.json')
    assert b['targets']==oracle['width_hash']
    assert [t['counts']for t in b['windows']]==oracle['episode_counts']
    assert mock['profile']==ID and mock['source']==digest(ROOT/'dispatch.py') and not mock['hardware_commands']
    assert len(mock['rows'])==len(r)==8
    for z,t,j in zip(a['windows'],r,mock['rows']):
        assert z['n']==t['n']==j['windows'] and z['hash']==t['log'] and z['inputs']==t['inputs']
        assert z['max_error_rad']<1.e-10 and not any(z[k]for k in ('arm_differences','goal_differences','phase_differences'))
        assert [list(pair)for pair in zip([0]+j['indices'],j['goals'])]==z['changes']
        assert z['targets']==j['target_hash'] and j['same_as_projection']
        assert z['first_handoff']==[k for k,g in z['changes'] if g==5][:1]
    live=read(ROOT/'live.json')
    assert live['profile']==ID and live['transport']=='0x17' and not live['hardware_commands']
    assert live['inference_ready'] and live['frames']>0 and live['can_rx_delta']>0 and live['can_tx_delta']==0
    assert live['frames']==live['complete']==live['continuous']==live['feedback']
    assert live['source']==digest(ROOT/'preview_audit.py')
    passive=read(ROOT/'passive_status.json')
    assert passive['source']==digest(ROOT/'passive.py') and passive['tx_delta']==0
    assert not live['start_available'] and live['status_zero']>0 and set(passive['status'])=={'0000000000000000'}
    assert len(passive['motors'])==6 and all(set(k)=={'0x0'} for k in passive['motors'].values())
    assert all(t>0 for t in passive['pairs'].values()) and len(passive['pairs'])==3
    src=next(x['log']for x in map(json.loads,(ROOT/'panel_private.jsonl').read_bytes().splitlines())if x.get('log'))
    from itertools import islice
    with (WORK/'policy_runs'/(src+'.jsonl')).open('rb')as f:
        sample=[json.loads(x)for x in islice(f,sum(live['read_only_events'].values()))]
    assert hashlib.sha256(json.dumps(sample,sort_keys=True).encode()).hexdigest()==live['preview_hash']
    assert sample[0]['task']==ID and sample[0]['policy']==cfg
    intent=sample[1:]
    assert all(z['mode']=='preview'and not z.get('sent')and not z.get('pika_write_sent') for z in intent)
    assert [i for i,z in enumerate(intent[:live['frames']])if z['q'][6]==0]==live['anomalous_widths']['indices']
    assert all(z['pika_target_mm']==55 for z in intent[:live['frames']])
    swap=read(ROOT/'switch_private.json')
    assert swap['old_closed'] and swap['normal_close'] and swap['checked'] and swap['visible']
    hands=lambda g:[x.split()[0] for x in swap[g] if '控制与遥操'in x or 'Joint Control'in x]
    assert hands('before')==hands('after')==swap['manual'] and len(swap['manual'])>0
    old=read(ROOT/'backup'/REG)
    return dict(id=ID,selected=opened['selected'],version=TITLE,model=EXPECT,previous_model=old[SUSTAIN]['sha256'],
        step=1560,selected_head=BEST,aligned_parent=PARENT,a23=HEAD,jaw_epoch=13,oracle=oracle,
        approach=cfg['approach'],retain=cfg['retain_step'],manifest=MANIFEST,
        family=cfg['family'],mode=opened['mode'],mm=[cfg['gripper_close_mm'],cfg['field_m6']['cube_mm'],cfg['gripper_open_mm']],
        duration=cfg['duration'],transport=cfg['gripper_transport'],changes=inst,window_visible=opened['visible'],
        manual_window_unchanged=True,normal_close=True,preview_available=opened['preview_available'],
        live_preview=True,preview=live,passive=passive,physical_execution=False,old_profiles_intact=True,ui_at_utc=swap['at'],
        new_profile_fields=sorted(k for k in cfg if cfg[k]!=old[SUSTAIN].get(k)),
        before_files=len(before),after_files=len(after),offline=a,registered=b,mock_dispatch=mock,
        code={p.name:digest(p)for p in sorted(ROOT.glob('*.py'))})
if __name__=='__main__':
    data=audit(Path(sys.argv[1]).resolve())
    if '--record' in sys.argv:record(ROOT/'evidence.json',data)
    assert read(ROOT/'evidence.json')==data
    print('PASS',ID,data['offline']['n'],data['registered']['n'],data['ui_at_utc'])
