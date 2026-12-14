"""Create a separate replay directory for the E03 15/55 mm entry."""
from pathlib import Path
import hashlib,json,shutil,sys
BASE='B3-Drawer-J35-OBS55-P0-E03-20261214'
KEY='B3-Drawer-J35-OBS55-P0-E03-15-20261214'
NAME='E03 15/55 mm'
REPORT=f'verified-{KEY}.json'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def make(station,stage,out):
    profiles=read(station/'profiles.json')
    original=profiles[BASE]
    assert KEY not in profiles and not (station/REPORT).exists()
    assert not any(p['task']=='B3' and p['version']==NAME for p in profiles.values())
    assert original['sha256']=='cfc407fd60fa6ecd5ccb1e7ff938f9eccf47217d4503f55f634aacbd3195fc41'
    assert sha(station.parent/original['checkpoint'])==original['sha256']
    assert (original['gripper_close_mm'],original['gripper_open_mm'],original['gripper_transport'])==(30,55,'pika_usb17')
    assert original['obs55_reacquire'] and original['epoch']==3
    profiles[KEY]=dict(original,version=NAME,gripper_close_mm=15)
    assert {k for k in original if original[k]!=profiles[KEY][k]}=={'version','gripper_close_mm'}
    stage.mkdir()
    (stage/'pika17_guard').mkdir()
    for f in [*station.glob('*.py'),*(station/'pika17_guard').glob('*.py'),
              station/f'verified-{BASE}.json',station/'verified-B3-Drawer-J35-OBS35-20261213.json']:
        shutil.copy2(f,stage/f.relative_to(station))
    save(stage/'profiles.json',profiles)
    save(out/'original.json',dict(profiles=sha(station/'profiles.json'),staged=sha(stage/'profiles.json'),
        unchanged={str(x.relative_to(stage)):sha(x) for x in stage.rglob('*') if x.is_file() and x.name!='profiles.json'}))
if __name__=='__main__':make(*map(Path,sys.argv[1:4]))
