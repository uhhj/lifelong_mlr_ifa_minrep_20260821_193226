"""Add four checkpoint choices using E10 controls without altering existing profiles."""
from pathlib import Path
import hashlib, json, sys, shutil
HERE=Path(__file__).resolve().parent
BASE={
  "mlr_ifa_policy.py": "b9f49ef8b8973534a794a42cb51741cc7c3d43334cbb82ed0965029379745f0f",
  "runner.py": "74c75a09b2fd65ae12a4cdd13eda76bb086d3d07edc345d2d82471fbb10e8d66",
  "desktop.py": "292c8e3a00a99e2ca753bc107205c0d5f5673e564a219f6d74ebfb1635e3dc12",
  "profiles.json": "2c0c9c93ac17b02edee2c7324a744b6880495a546d15916dbb98ce1f8a970d42",
  "pika_usb17.py": "a01e29c842dad5fb00eba79cb0f8e17291e6553bc7bab29595392635988137aa"
}
SHA={int(k):v for k,v in {
  "4": "35b4bf4e697b89fa02eb4806327ad47daa25e5694fcc8f40e0d88bbb7545b6ab",
  "7": "ca4a1d4f7cd05272c21f601fe503d450ce5ab42ae5d199a0342db22c1f1a665e",
  "31": "bd73ab55914bfd83c9b1632cd2e6704461f2f6c46803d22f22972e9b0d0ed933"
}.items()}
CFG='e52fc9df1e2e6f8d2659c97d0f1f76e7e030b6186f023a0c8021a0be458b9b26'
TASKS={'B1':(0,30,70),'I1':(1,30,70),'B3':(2,5,55)}
def key(t,e):
    return f'{t}-MLR-IFA-E{e}-20261216'
NEW=[('B1',31),('I1',31),('B3',7),('B3',4)]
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
    for t in TASKS:
        name='verified-'+key(t,10)+'.json'
        shutil.copy2(panel/name,HERE/name)
    ui=(panel/'desktop.py').read_text()
    assert ui.count("'MLR+IFA E10'")==1
    ui=ui.replace("'MLR+IFA E10'",'''f"MLR+IFA E{self.profile['epoch']}"''')
    compile(ui,'desktop.py','exec')
    (HERE/'desktop.py').write_text(ui)
    return KEYS
if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1]).resolve())))
