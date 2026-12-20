"""Recompute installation evidence and read-only preview results from local records."""
from stage import *
from install import verified
from preview import inspect
def audit(s):
    before=read(ROOT/'before.json')
    inst=read(ROOT/'installed.json')
    panel=read(ROOT/'menus_installed.json')
    assert panel==read(ROOT/'menus_stage.json')
    opened=read(ROOT/'idle.log')
    assert opened['visible'] and all(opened[k]==v for k,v in panel.items())
    assert panel['selected']==ID and panel['mode']=='idle' and panel['verified'] and not panel['linked']
    assert panel['preview_available'] and not panel['hardware_commands']
    assert [z['id'] for z in panel['choices']]==[M7,E1,E100,REF,ID]
    assert check_entry(s)==inst['count']==44 and inst['old_count']==43
    assert verified(s)==inst['changed'] and all_hash(s)=={**before,**inst['changed']}
    assert inst['old_registry']==digest(ROOT/'backup'/REG)==inst['backup']==before[REG]
    assert set(inst['changed'])=={REG,PROOF} and len(before)==147
    after=all_hash(s)
    assert all(after[n]==h for n,h in before.items() if n!=REG)
    cfg=check_base(s)
    a=read(ROOT/'stage_preview.json')
    b=read(ROOT/'installed_preview.json')
    for v in [a,b]:
        assert v['profile']==ID and v['sha256']==EXPECT and v['step_file_sha']==HEAD
        assert v['source']==digest(ROOT/'validate.py') and v['hardware_commands']==0
        assert v['pipeline']==a['pipeline'] and v['duration']==30
        assert v['registry']==digest(s/REG) and v['decoded_mm']==a['decoded_mm']
        assert v['n']==sum(x['n']for x in v['windows'])
        assert all(sum(x['counts'])==x['n']for x in v['windows'])
    assert b['n']==994 and [r['n']for r in b['windows']]==[148,142,704]
    assert all(r['same_arm_as_selected'] and r['same_logits_as_a23']for r in b['windows'])
    l=read(ROOT/'live1.json')
    file=WORK/'policy_runs'/(l['log']+'.jsonl')
    again=json.loads(json.dumps(inspect(s,file),allow_nan=False))
    assert all(l[k]==v for k,v in again.items())
    assert l['software']==digest(ROOT/'preview.py')and l['closed'] and set(l['operations'])=={'close','beat'}
    assert l['model']==EXPECT and l['head']==HEAD and not l['hardware_commands']
    stamps=[json.loads(x)for x in (file.with_suffix('')/'inputs.jsonl').read_bytes().splitlines()if x]
    short=[len(w['window']) for w in stamps if not w['plan']['ready']]
    assert all(len(w['window'])<8 for w in stamps[:len(short)]) and len(stamps)-len(short)==l['n']
    assert l['source_windows']==len(stamps)
    observed=('0x0001010001000000' in ' '.join(l['messages']))
    assert observed and not l['last_ready'] and l['ready']==0
    sdk=Path((s/'sdk_python').read_text().strip())
    spec=next((sdk.parent.parent/'lib').glob('python*/site-packages/piper_sdk/piper_msgs/msg_v2/feedback/arm_feedback_status.py'))
    assert 'STANDBY = 0x00' in spec.read_text() and 'EMERGENCY_STOP = 0x01' in spec.read_text()
    summary={k:t for k,t in l.items()if k not in ('messages','channels','log')}
    summary.update(warmup_lengths=short,arm_status='0x0001010001000000',status_source=digest(spec))
    out=dict(id=ID,version=cfg['version'],family=cfg['family'],execution_mode=cfg['execution_mode'],
       duration=cfg['duration'],transport=cfg['gripper_transport'],mm=[cfg['gripper_close_mm'],cfg['field_m6']['cube_mm'],cfg['gripper_open_mm']],
       previous_model=PARENT,model=EXPECT,selected_head=BEST,a23=HEAD,epoch=15,step=1440,jaw_epoch=13,
       selected=panel['selected'],other_versions=len(panel['choices'])-1,window_visible=opened['visible'],mode=panel['mode'],
       new_profile_fields=sorted(k for k,v in cfg.items()if v!=read(ROOT/'backup'/REG)[REF].get(k)),
       station_unchanged_python=sum(n.endswith('.py') for n in before),changes=inst,
       before=digest(ROOT/'before.json'),loader=before['ready_predictor.py'],runner=before['runner.py'],
       code={p.name:digest(p)for p in sorted(ROOT.glob('*.py'))},offline=a,registered=b,live=summary)
    if not (ROOT/'receipt.json').exists():record(ROOT/'receipt.json',out)
    assert read(ROOT/'receipt.json')==out
    print('PASS',ID,a['n'],b['n'],l['n'],l['ready'])
if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
