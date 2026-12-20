"""Recompute the completed installation and archived replay evidence, with no device access."""
from stage import *
from install import verified
def audit(s):
    before=read(ROOT/'before.json')
    inst=read(ROOT/'installed.json')
    panel=read(ROOT/'menus_installed.json')
    assert panel==read(ROOT/'menus_stage.json')
    opened=read(ROOT/'idle.log')
    assert opened['visible'] and all(opened[k]==v for k,v in panel.items())
    assert panel['selected']==ID and panel['mode']=='idle' and panel['verified'] and not panel['linked']
    assert panel['preview_available'] and not panel['hardware_commands']
    assert [z['id'] for z in panel['choices']]==[M7,E1,E100,REF,STEADY,ID]
    assert check_entry(s)==inst['count']==45 and inst['old_count']==44
    assert verified(s)==inst['changed'] and all_hash(s)=={**before,**inst['changed']}
    assert inst['old_registry']==before[REG]
    assert all(inst['backup'][k]==before[k]==digest(ROOT/'backup'/k) for k in (REG,RUN))
    assert set(inst['changed'])==set(FILES) and len(before)==197
    after=all_hash(s)
    assert all(after[n]==h for n,h in before.items() if n not in (REG,RUN))
    cfg=check_base(s)
    a=read(ROOT/'stage_preview.json')
    b=read(ROOT/'installed_preview.json')
    mock=read(ROOT/'mock_dispatch.json')
    r=read(TRAIN/'sustain_verification.json')
    for v in [a,b]:
        assert v['profile']==ID and v['sha256']==EXPECT and v['step_file_sha']==HEAD
        assert v['source']==digest(ROOT/'validate.py') and v['hardware_commands']==0
        assert v['pipeline']==a['pipeline'] and v['duration']==30
        assert v['registry']==digest(s/REG) and v['decoded_mm']==a['decoded_mm']
        assert v['runner']==digest(s/RUN) and v['adapter']==digest(s/MODULE)
        assert v['n']==sum(x['n']for x in v['windows'])
        assert all(sum(x['counts'])==x['n']for x in v['windows'])
    assert b['n']==1832 and [x['n']for x in b['windows']]==[261,214,172,278,203,704]
    assert mock['profile']==ID and mock['source']==digest(ROOT/'dispatch.py') and not mock['hardware_commands']
    assert len(mock['rows'])==len(r['records'])==6
    for z,t,j in zip(b['windows'],r['records'],mock['rows']):
        assert z['n']==t['rows']==j['windows'] and z['hash'] and z['inputs']==t['inputs']
        assert z['max_error_rad']<1.e-10 and z['same_logits_as_a23'] and z['phase'] and z['component'] and z['embedding']
        assert z['changes']==j['goals'] and z['targets']==j['target_hash'] and j['same_as_projection']
    swap=read(ROOT/'switch_private.json')
    assert swap['old_closed'] and swap['normal_close'] and swap['checked'] and swap['visible']
    hands=lambda g:[x.split()[0] for x in swap[g] if '控制与遥操'in x or 'Joint Control'in x]
    assert hands('before')==hands('after')==swap['manual'] and len(swap['manual'])>0
    old=read(ROOT/'backup'/REG)
    return dict(id=ID,selected=opened['selected'],version=TITLE,model=EXPECT,previous_model=old[STEADY]['sha256'],
        step=1560,selected_head=BEST,aligned_parent=PARENT,a23=HEAD,jaw_epoch=13,
        family=cfg['family'],mode=opened['mode'],mm=[cfg['gripper_close_mm'],cfg['field_m6']['cube_mm'],cfg['gripper_open_mm']],
        duration=cfg['duration'],transport=cfg['gripper_transport'],changes=inst,window_visible=opened['visible'],
        manual_window_unchanged=True,normal_close=True,preview_available=opened['preview_available'],
        live_preview=False,physical_execution=False,old_profiles_intact=True,ui_at_utc=swap['at'],
        new_profile_fields=sorted(k for k in cfg if cfg[k]!=old[STEADY].get(k)),
        before_files=len(before),after_files=len(after),offline=a,registered=b,mock_dispatch=mock,
        code={p.name:digest(p)for p in sorted(ROOT.glob('*.py'))})
if __name__=='__main__':
    data=audit(Path(sys.argv[1]).resolve())
    if '--record' in sys.argv:record(ROOT/'evidence.json',data)
    assert read(ROOT/'evidence.json')==data
    print('PASS',ID,data['offline']['n'],data['registered']['n'],data['ui_at_utc'])
