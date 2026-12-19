"""Read-only, post-installation audit using offline replay hashes. Exports summaries only."""
from stage_a23 import *

def audit(s):
    p=check_base(s)
    meta=read(ROOT/'installed.json')
    before=read(ROOT/'before.json')
    backup=ROOT/'backup'
    for k in OLD:
        assert digest(backup/k)==before[k]==meta['previous'][k]
    assert all_hash(s)=={**before,**meta['hashes']}
    verified=verify_delta(s,read(backup/'profiles.json'))
    assert verified==read(ROOT/'staged.json')
    assert all(v==meta[k]for k,v in verified.items())
    a=(backup/'runner.py').read_text()
    b=(s/'runner.py').read_text()
    delta=''.join(difflib.unified_diff(a.splitlines(True),b.splitlines(True),'a/runner.py','b/runner.py'))
    assert delta==(CAND/'runner.patch').read_text()
    assert [x[1:].strip()for x in delta.splitlines()if x.startswith('+')and not x.startswith('+++')]==[
        "if 'jaw_step' in profile:",'from ready_predictor import I2Ready','return I2Ready(profile)']
    proof=read(ROOT/'stage_preview.json')
    end=read(ROOT/'installed_preview.json')
    old=read(BASE/'endtoend_A23.json')
    assert proof['n']==3408 and proof['targets']==read(PK/'validation_preview.json')['compare']['intent_hash']
    for r in (proof,end):
        assert r['n']==sum(x['n']for x in r['windows'])and len(r['windows'])==8
        assert r['profile']==ID and r['epoch']==13 and r['arm_epoch']==15 and r['duration']==30
        assert r['hashes']==meta['hashes'] and r['source']==digest(ROOT/'preview_a23.py')
        assert r['mock_targets']==old['goals']==[55,5,55,30,55] and r['decoded_mm']==old['packet']
        assert r['hardware_commands']==0 and r['pipeline']['cameras']==2 and r['pipeline']['frames']==8
    assert len(old['measurements'])==8 and end['n']==3913
    for o,n in zip(old['measurements'],end['windows']):
        assert (o['index'],o['n'],o['arm_hash'],o['intents'])==(n['i'],n['n'],n['axes'],n['targets'])
        assert sum(n['counts'])==n['n']
        if n['i']>=3:assert n['changes']==[55,5,55,30,55,5]
    assert [sum(r['counts'][i]for r in end['windows'])for i in range(3)]==end['totals']
    menu=read(ROOT/'menus_installed.json')
    assert menu==read(ROOT/'menus_stage.json') and menu['mode']=='idle' and menu['selected']==ID
    assert menu['verified'] and menu['preview_available']and not menu['hardware_commands']and not menu['linked']
    assert [z['id']for z in menu['choices']]==[M7,E1,E100,ID]
    panel=read(ROOT/'idle.log')
    assert all(panel[n]==val for n,val in menu.items()) and panel['visible']
    src={k:digest(ROOT/k) for k in ('stage_a23.py','panel_a23.py','install_a23.py','preview_a23.py','audit_a23.py')}
    doc=dict(profile=ID,version=p['version'],arm_sha=p['sha256'],head_sha=p['jaw_step']['sha256'],
             identity=read(PK/'menu.json')['candidate_profile'],delivery=digest(PK/'handoff.json'),
             state='installed',duration=p['duration'],transport='Pika USB 0x17',
             mm=[p['gripper_close_mm'],p['field_m6']['cube_mm'],p['gripper_open_mm']],
             registry=meta,selection=menu,window_visible=panel['visible'],staged=proof,installed=end,
             real_time_preview=False,hardware_commands=0,files=src,loader_patch=digest(CAND/'runner.patch'))
    path=ROOT/'deployment.json'
    if not path.exists():record(path,doc)
    assert read(path)==doc
    print('PASS installed',meta['count'],ID,proof['n'],end['n'],end['totals'])
if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
