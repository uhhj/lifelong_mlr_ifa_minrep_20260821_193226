"""Recheck deployment against the preserved catalog and offline records, without controller access."""
from stage import *
from install import verified
from itertools import islice

def audit(s):
    before=read(ROOT/'before.json')
    inst=read(ROOT/'installed.json')
    panel=read(ROOT/'menus_installed.json')
    assert panel==read(ROOT/'menus_stage.json')
    opened=json.loads((ROOT/'panel.log').read_text().splitlines()[0])
    assert opened['visible'] and all(opened[k]==v for k,v in panel.items())
    assert panel['selected']==ID and panel['mode']=='idle' and panel['verified'] and not panel['linked']
    assert panel['preview_available'] and not panel['hardware_commands']
    assert [z['id']for z in panel['choices']]==[M7,E1,E100,REF,STEADY,SUSTAIN,PREVIOUS,ID]
    assert check_entry(s)==inst['count']==47 and inst['old_count']==46
    assert verified(s)==inst['changed'] and all_hash(s)=={**before,**inst['changed']}
    assert inst['old_registry']==before[REG]
    assert all(inst['backup'][k]==before[k]==digest(ROOT/'backup'/k)for k in (REG,RUN))
    assert set(inst['changed'])==set(FILES) and len(before)==201
    after=all_hash(s)
    assert all(after[n]==h for n,h in before.items() if n not in (REG,RUN))
    cfg=check_base(s)
    a=read(ROOT/'stage_preview.json')
    b=read(ROOT/'native_val.json')
    mock=read(ROOT/'mock_dispatch.json')
    logs=read(BUNDLE/'lock.json')['records']
    ref=read(BUNDLE/'held_fixed.json')
    masks=read(BUNDLE/'reconstructed.json')
    for v,k in [(a,'validate'),(b,'native_val')]:
        assert v['profile']==ID and v['source']==digest(ROOT/(k+'.py'))and v['hardware_commands']==0
        assert v['pipeline']==a['pipeline'] and v['duration']==30
        assert v['registry']==digest(s/REG) and v['decoded_mm']==a['decoded_mm']
        assert v['runner']==digest(s/RUN) and v['adapter']==digest(s/MODULE)
        assert v['n']==sum(x['n']for x in v['windows'])
        assert all(sum(x['counts'])==x['n']for x in v['windows'])
    assert a['n']==1958 and b['n']==3408
    oracle=read(ROOT/'oracle.json')
    assert b['targets']==oracle['goals'] and b['phase_hash']==oracle['stage']
    assert [t['counts']for t in b['windows']]==oracle['episode_counts']
    assert b['private']==digest(ROOT/'native_val_private.npz') and oracle['digest']==digest(ROOT/'oracle_private.npz')
    assert mock['profile']==ID and mock['source']==digest(ROOT/'dispatch.py') and not mock['hardware_commands']
    assert len(mock['rows'])==len(logs)==len(ref)==len(masks)==5
    for z,t,j,r,u in zip(a['windows'],logs,mock['rows'],ref,masks):
        assert z['n']==t[3]==j['windows'] and z['hash']==t[1] and z['inputs']==t[2]
        assert z['cache']==r['private'] and z['images']==u['image_digest']
        assert z['max_error_rad']<1.e-6 and not z['goal_differences'] and not z['phase_differences']
        assert [list(pair)for pair in zip([0]+j['indices'],j['goals'])]==z['changes']
        assert z['changes']==[[0,55]]+r['summary']['contact']['decisions']
        assert z['targets']==j['target_hash'] and j['same_as_projection']
        assert z['first_handoff']==[k for k,g in z['changes'] if g==5][:1]
    drift=read(ROOT/'paired_precision.json')
    serial=read(ROOT/'serial_precision.json')
    assert not b['original_cache_pass'] and drift['cached']['max_rad']==b['max_error_rad']
    assert drift['visual_rows']==0 and serial['teacher']==[0.,0.]
    assert serial['widths']==serial['phases']==0 and serial['n']==b['n']
    assert serial['features']==serial['proposal']==serial['movement']['max_rad']==serial['logit_peak']==serial['mix_peak']==0
    assert serial['modes']['active_component']==serial['modes']['single']['index']!=serial['modes']['teacher']['index']
    assert serial['source']==digest(ROOT/'serial_precision.py') and drift['source']==digest(ROOT/'paired_precision.py')
    assert serial['index']==drift['cached']['worst'] and serial['sustain_weight']==1.
    assert oracle['candidate']==MANIFEST and oracle['source']==digest(ROOT/'oracle.py')
    live=read(ROOT/'preview_status.json')
    assert live['profile']==ID and live['script']==digest(ROOT/'readonly.py')
    assert live['selected'] and live['mode']=='preview' and not live['execution_started']
    assert live['hardware_commands']==live['can_tx_delta']==0
    passive=read(ROOT/'passive_status.json')
    assert passive['source']==digest(ROOT/'passive.py') and passive['tx_delta']==0
    motor=json.loads((ROOT/'broker_private.jsonl').read_bytes().splitlines()[0])
    assert motor['source']==digest(ROOT/'motor_read.py') and motor['n']>0
    motor.pop('newest_ns')
    src=next(x['log']for x in map(json.loads,(ROOT/'panel_private.jsonl').read_bytes().splitlines())if x.get('log'))
    with (WORK/'policy_runs'/(src+'.jsonl')).open('rb')as f:
        sample=[json.loads(x)for x in islice(f,sum(live['events'].values()))]
    assert hashlib.sha256(json.dumps(sample,sort_keys=True).encode()).hexdigest()==live['archive_sha']
    assert sample[0]['task']==ID and sample[0]['policy']==cfg
    assert not any(z.get('sent') or z.get('pika_write_sent') or z.get('pika_17_dispatch')for z in sample)
    switch=read(ROOT/'switch_private.json')
    assert 'verified preview'in switch['checked']and switch['visible']and live['manual_preserved']
    old=read(ROOT/'backup'/REG)
    return dict(id=ID,selected=opened['selected'],version=TITLE,model=EXPECT,previous=PREVIOUS,
        step=1560,a23=HEAD,jaw_epoch=13,oracle=oracle,approach=cfg['approach'],
        retain=cfg['retain_step'],transition=cfg['settle_transition'],held=cfg['settle_held'],manifest=MANIFEST,
        family=cfg['family'],mm=[cfg['gripper_close_mm'],cfg['field_m6']['cube_mm'],cfg['gripper_open_mm']],
        duration=cfg['duration'],transport=cfg['gripper_transport'],changes=inst,window_visible=opened['visible'],
        preview_available=opened['preview_available'],preview=live,passive=passive,motor=motor,physical_execution=False,
        old_profiles_intact=True,ui_at_utc=switch['start_utc'],
        new_profile_fields=sorted(k for k in cfg if cfg[k]!=old[PREVIOUS].get(k)),
        before_files=len(before),after_files=len(after),offline=a,registered=b,mock_dispatch=mock,
        precision=dict(batched=drift,serial=serial),
        code={p.name:digest(p)for p in sorted(ROOT.glob('*.py'))})
if __name__=='__main__':
    data=audit(Path(sys.argv[1]).resolve())
    if '--record' in sys.argv:record(ROOT/'evidence.json',data)
    assert read(ROOT/'evidence.json')==data
    print('PASS',ID,data['offline']['n'],data['registered']['n'],data['ui_at_utc'])
