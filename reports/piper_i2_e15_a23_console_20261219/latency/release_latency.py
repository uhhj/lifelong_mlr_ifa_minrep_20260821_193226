"""Offline checks and atomic replacement of one I2 inference source. No console sessions are started."""
from stage_latency import *
from install_a23 import put
from unittest.mock import patch
import panel_a23


def inspect_panel(loc):
    captured=[]
    with patch.object(panel_a23,'record',lambda path,item:captured.append(item)):
        panel_a23.verify(loc,'installed')
    assert captured==[read(INITIAL/'menus_installed.json')]
    return captured[0]


def inputs(v):
    src=read(D/'stage.json')
    old=expected()
    new={**old,NAME:src['new']}
    assert src['profile']==ID and src['previous']==old[NAME]
    assert src['source']==digest(D/'stage_latency.py')
    assert digest(D/NAME)==new[NAME] and new[NAME]!=old[NAME]
    assert digest(D/'backup'/NAME)==old[NAME]
    assert all_hash(v)==new
    assert check_base(v)==read(v/'profiles.json')[ID]
    return old,new


def verify_replay():
    stage=read(D/'stage.json')
    full=read(D/'comparison.json')
    site=read(D/'paired.json')
    clock=read(D/'clock.json')
    for doc,code in ((full,'compare_windows.py'),(site,'compare_preview.py'),(clock,'stream_check.py')):
        assert doc['source']==digest(D/code) and doc['profile']==ID
        assert doc['new']==stage['new'] and doc['old']==stage['previous']
        assert doc['hardware_commands']==0
    assert site['raw']==clock['site']==read(INITIAL/'preview_recheck.json')['raw_sha']
    assert site['inputs']==read(INITIAL/'preview_recheck.json')['input_sha']
    assert site['windows']==193 and site['partial']==3 and not site['changes'] and site['max_error']==0
    assert len(site['edges'])==15 and site['cached_ms'][1]<site['base_ms'][1]
    assert full['all_predictions_and_traces_identical']
    for k,m,n in (('validation','staged',3408),('historical','installed',3913)):
        x=full[k]
        assert x['count']==n and x['changed']==[0]*4 and sum(x['batches'].values())==n
        assert x['windows']==read(INITIAL/'deployment.json')[m]['windows']
    assert clock['timing_only'] and clock['deadline_ms']==150 and len(clock['runs'])==6
    assert all(len(r['trials'])==3 and r['windows']>0 for r in clock['runs'])
    assert (full['mock_targets'],full['decoded_mm'])==tuple(read(INITIAL/'installed_preview.json')[k] for k in ('mock_targets','decoded_mm'))


def main(s,v,mode):
    assert __debug__ and s!=v and s.parent==v.parent==D.parent.parent
    assert v.name=='.stage_i2_e15_a23_latency_20261220'
    old,new=inputs(v)
    target=s/NAME
    assert target.is_file() and not target.is_symlink()
    assert check_base(s)==read(s/'profiles.json')[ID]
    if mode=='inspect':
        assert all_hash(s)==old
        menu=inspect_panel(v)
        assert all_hash(s)==old
        record(D/'stage_panel.json',menu)
        return
    assert mode in ('install','audit')
    verify_replay()
    pane=read(D/'stage_panel.json')
    if mode=='install':
        assert not (D/'release.json').exists() and all_hash(s)==old
        put(v/NAME,target)
    try:
        assert all_hash(s)==new and digest(target)==digest(v/NAME)
        assert inspect_panel(s)==pane
        assert digest(s/'runner.py')==old['runner.py'] and digest(s/'desktop.py')==old['desktop.py']
        assert 'confirm_deadline=now+150_000_000' in (s/'runner.py').read_text()
        assert all_hash(s)==new
        files=['stage.json','stage_panel.json','comparison.json','paired.json','clock.json','release_latency.py']
        doc=dict(profile=ID,state='installed',changed=[NAME],unchanged=len(old)-1,
                 restored_menu=pane['selected'],before=old[NAME],after=new[NAME],
                 backup=digest(D/'backup'/NAME),registry_count=pane['count'],panel_matches=True,
                 runner=old['runner.py'],desktop=old['desktop.py'],profiles=old['profiles.json'],
                 evidence={f:digest(D/f)for f in files},hardware_commands=0,live_preview=False)
        if mode=='install':record(D/'release.json',doc)
        assert doc==read(D/'release.json')
    except BaseException:
        if mode=='install' and digest(target)==new[NAME]:
            put(D/'backup'/NAME,target)
            assert all_hash(s)==old
        raise
    print('PASS',mode,ID,doc['after'])


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),sys.argv[3])
