"""Add E100 choices using E10 controls without altering existing profiles."""
from pathlib import Path
import hashlib, json, sys, shutil
HERE=Path(__file__).resolve().parent
BASE={
  "desktop.py": "f4bc3abd83cc2ee3adcc6388c917292286883150de14230745d355b4524f8299",
  "profiles.json": "869a0a5801d2195f467e6f7b515f7d1563bb694eac72d935a6c4740894fad4da",
  "runner.py": "74c75a09b2fd65ae12a4cdd13eda76bb086d3d07edc345d2d82471fbb10e8d66",
  "mlr_ifa_policy.py": "b9f49ef8b8973534a794a42cb51741cc7c3d43334cbb82ed0965029379745f0f",
  "pika_usb17.py": "a01e29c842dad5fb00eba79cb0f8e17291e6553bc7bab29595392635988137aa"
}
SHA={100:"77d0244e2e2efc303a84aced7d0e3b1fd6c71527276af264cd4d339126f923fc"}
CFG='e52fc9df1e2e6f8d2659c97d0f1f76e7e030b6186f023a0c8021a0be458b9b26'
TASKS={'B1':(0,30,70),'I1':(1,30,70),'B3':(2,5,55)}
def key(t,e):
    return f'{t}-MLR-IFA-E{e}-20261216'
NEW=[(t,100) for t in TASKS]
KEYS=[key(t,e) for t,e in NEW]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def save(p,x):
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def build(panel):
    assert HERE!=panel and HERE.parent==panel.parent
    assert all(sha(panel/k)==v for k,v in BASE.items())
    old=read(panel/'profiles.json')
    profiles=old.copy()
    for task,epoch in NEW:
        original=old[key(task,10)]
        k=key(task,epoch)
        assert (original['task_index'],original['gripper_close_mm'],original['gripper_open_mm'])==TASKS[task]
        assert original['config_sha256']==CFG and original['gripper_transport']=='pika_usb17'
        assert k not in old
        cp=Path(original['checkpoint']).with_name(f'ep{epoch-1:03d}.pt')
        assert sha(panel.parent/cp)==SHA[epoch]
        profiles[k]=dict(original,version=original['version'].replace('E10',f'E{epoch}'),
                         epoch=epoch,updates=2696*epoch,checkpoint=str(cp),sha256=SHA[epoch])
    save(HERE/'profiles.json',profiles)
    for src in panel.glob('*.py'):
        shutil.copy2(src,HERE/src.name)
    for name in ['pika17_guard','pika_vendor']:
        shutil.copytree(panel/name,HERE/name,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(panel/'sdk_python',HERE/'sdk_python')
    for old_key,profile in old.items():
        if profile.get("family")=="MLR+IFA":
            name='verified-'+old_key+'.json'
            shutil.copy2(panel/name,HERE/name)
    return KEYS
if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1]).resolve())))
