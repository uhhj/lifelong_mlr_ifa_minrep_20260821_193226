"""Prepare one additional B3 profile in a separate console tree."""
from pathlib import Path
import hashlib,sys,shutil,json
KEY='B3-Drawer-J35-OBS55-E03-Retry15-20261214'
OLD='B3-Drawer-J35-OBS55-P0-E03-15-20261214'
LABEL='E03-R 重抓 15/55 mm'
REPORT='verified-'+KEY+'.json'
PKG='b3_retry15'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def prepare(station,stage,out):
    root=out.parent
    m=read(root/'manifest.json')
    assert sha(root/'candidate.npz')==m['residual']=='9368b16017be4867e150c1fd23ec526b1ab2cb1f2192ab34c8c991341cc50425'
    assert all(sha(root/n)==h for n,h in m['source_hashes'].items())
    profiles=read(station/'profiles.json')
    old=profiles[OLD]
    assert old['sha256']==m['base']==sha(station.parent/old['checkpoint'])
    assert [old[k] for k in ['gripper_close_mm','gripper_open_mm','gripper_transport']]==[15,55,'pika_usb17']
    assert KEY not in profiles and not any(z['version']==LABEL for z in profiles.values())
    assert not (station/PKG).exists() and not (station/REPORT).exists()
    stage.mkdir()
    for p in [*station.glob('*.py'),*(station/'pika17_guard').glob('*.py'),station/'sdk_python']:
        to=stage/p.relative_to(station)
        to.parent.mkdir(exist_ok=True)
        shutil.copy2(p,to)
    source=stage/'runner.py'
    assert sha(source)=='f30276f38c97a09d96c9dcecda3eca23f617c1f45f67a0d07748d0cf2ae49fb5'
    hook="    if profile.get('predictor') == 'b3_state5':\n        from b3_state5_policy import DrawerPredictor"
    dispatch="""    if profile.get('predictor') == 'b3_state5':
        if profile.get('e03_retry15'):
            from b3_retry15.transfer import RetryPredictor
            return RetryPredictor(profile)
        from b3_state5_policy import DrawerPredictor"""
    s=source.read_text()
    assert s.count(hook)==1
    source.write_text(s.replace(hook,dispatch))
    pkg=stage/PKG
    pkg.mkdir()
    (pkg/'__init__.py').write_text('"""B3 retry predictor."""\n')
    for n in ['candidate.npz','grasp.py']:shutil.copy2(root/n,pkg/n)
    tr=(root/'transfer.py').read_text()
    assert tr.count('from grasp import ')==1
    (pkg/'transfer.py').write_text(tr.replace('from grasp import ','from .grasp import '))
    for p in [source,*pkg.glob('*.py')]:compile(p.read_bytes(),str(p),'exec')
    profiles[KEY]=dict(old,version=LABEL,e03_retry15=True,residual_sha256=m['residual'])
    save(stage/'profiles.json',profiles)
    unchanged={str(p.relative_to(stage)):sha(p) for p in stage.rglob('*') if p.is_file() and PKG not in p.parts and p.name not in ('runner.py','profiles.json')}
    assert all(sha(station/n)==h for n,h in unchanged.items())
    save(out/'baseline.json',dict(unchanged=unchanged,old={n:sha(station/n) for n in ['runner.py','profiles.json']},
        new={n:sha(stage/n) for n in ['runner.py','profiles.json']},package={p.name:sha(p) for p in pkg.iterdir()}))
    print('stage ready',len(profiles),flush=True)
if __name__=='__main__':prepare(*map(Path,sys.argv[1:4]))
