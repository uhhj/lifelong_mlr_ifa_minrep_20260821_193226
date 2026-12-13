"""Create a separate trial directory and preserve the original catalog and adapter."""
from pathlib import Path
import json,hashlib,os,shutil

KEYS={"OBS":"B3-Drawer-J35-OBS35-20261213", "splice":"B3-Drawer-J35-JP010-20261213"}
LABELS={"OBS":"J35 + OBS35", "splice":"J35 + 原 J-P0 10 · 直接交接"}
J="B3-Drawer-J35-20261213"
P="B3-Drawer-JP0-10-20261213"

def read(p):
    return json.loads(p.read_bytes())

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for x in iter(lambda:f.read(1<<22),b""):
            h.update(x)
    return h.hexdigest()

def model_ref(p):
    return {k:p[k] for k in ("epoch","updates","sha256","checkpoint")}

def prepare(station,trial,work):
    run=station.parents[1]/"offline_diagnostics/b3_drawer_staged_20261213"
    result=read(run/"verified.json")
    assert result["verified"]
    front,post=result["index"]["weights"]
    before=result["index"]["journal"]
    assert all(digest(station/k)==v for k,v in before.items())
    lock=read(run/'scores/locked.json')
    assert lock==result["selection"]["lock"]
    head=run/'OBS/ema_035.pt'
    assert lock["selected"]["OBS"]["epoch"]==35
    assert digest(head)==lock["selected"]["OBS"]["weight"]==result["training"]["OBS"]["done"]["hashes"][head.name]
    old=read(station/"profiles.json")
    assert len(old)==15 and all(k not in old for k in KEYS.values())
    assert [old[j]['sha256'] for j in (J,P)]==[front,post]
    for j in [J,P]:
        p=old[j]
        assert digest(station.parent/p['checkpoint'])==p['sha256']
        assert p['gripper_transport']=='pika_usb17' and [p['gripper_close_mm'],p['gripper_open_mm']]==[30,70]
        assert not p.get('gripper_close_below_feedback') and 'start_range' not in p
    assert not old[J].get('prior_close_occupancy') and old[P]['prior_close_occupancy']==[1,8,24,48]
    table=dict(old)
    entries={}
    for variant,key in KEYS.items():
        late=dict(model_ref(old[P]),prior_close_occupancy=old[P]['prior_close_occupancy'])
        if variant=="OBS":
            late['post_head']=dict(checkpoint=os.path.relpath(head,station.parent),sha256=digest(head),
                                   epoch=35,updates=35*321)
        stages=dict(variant=variant,front=model_ref(old[J]),post=late)
        info=late.get("post_head",model_ref(old[P]))
        table[key]=dict(old[J],**info,version=LABELS[variant],staged=stages)
        entries[variant]=dict(key=key,version=LABELS[variant],sha256=info['sha256'])
    backup=work/"before"
    backup.mkdir(exist_ok=True)
    trial.mkdir(exist_ok=True)
    for item in station.iterdir():
        if item.name in ("profiles.json","b3_state5_policy.py"):
            if not (backup/item.name).exists():
                shutil.copy2(item,backup/item.name)
            assert digest(item)==digest(backup/item.name)
        elif item.name in ("runner.py","catalog.py"):
            shutil.copy2(item,trial/item.name)
        elif item.name!="__pycache__" and not (trial/item.name).exists():
            (trial/item.name).symlink_to(item,target_is_directory=item.is_dir())
    shutil.copy2(work/"b3_state5_policy.py",trial/"b3_state5_policy.py")
    (trial/"profiles.json").write_text(json.dumps(table,indent=2,ensure_ascii=False)+"\n")
    return dict(entries=entries,front=front,base_post=post,runner=before["runner.py"],
                before=before["profiles.json"],old_adapter=before["b3_state5_policy.py"],
                after=digest(trial/"profiles.json"),adapter=digest(trial/"b3_state5_policy.py"))
