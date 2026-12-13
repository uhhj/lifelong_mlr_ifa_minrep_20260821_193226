"""Build a separate trial catalog and a rollback snapshot of the two changed files."""
import hashlib
import json
import os
import shutil

NEW = "B3-Drawer-JP0-10-20261213"
J = "B3-Drawer-J35-20261213"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def prepare(station, trial, work):
    run = station.parent.parent / 'offline_diagnostics/b3_drawer_j_p0_20261213'
    audit = read(run/'done.json')
    lock = read(run/'evaluation/locked.json')
    assert audit['verified'] and lock['epoch'] == 10
    ck = run/'weights/ema_010.pt'
    assert digest(ck) == lock['weight'] == audit['weight_hashes'][ck.name]
    assert digest(run/'evaluation/locked.json') == audit['report_hashes']['locked.json']
    base = audit['original_unchanged']
    assert digest(station/'profiles.json') == base['profiles']
    assert digest(station/'runner.py') == base['runner']
    assert digest(station/'b3_state5_policy.py') == base['adapter']
    table = read(station/'profiles.json')
    template = table[J]
    assert NEW not in table and template['sha256'] == base['orig_model']
    assert not any(p.get('prior_close_occupancy') for p in table.values())
    assert digest(station.parent/template['checkpoint']) == template['sha256']
    assert template['gripper_transport'] == 'pika_usb17'
    assert [template['gripper_close_mm'], template['gripper_open_mm']] == [30,70]
    assert not template.get('gripper_close_below_feedback')
    assert 'start_range' not in template
    assert audit['contract']['prior_close_occupancy'] == [1,8,24,48]
    assert audit['contract']['prior_scale'] == 2
    table[NEW] = dict(template, version="J-P0 10 · 闭爪历史+起拉", epoch=10, updates=3210,
                      checkpoint=os.path.relpath(ck, station.parent), sha256=lock['weight'],
                      prior_close_occupancy=audit['contract']['prior_close_occupancy'])
    backup = work/'before'
    backup.mkdir(exist_ok=True)
    trial.mkdir(exist_ok=True)
    for f in station.iterdir():
        if f.name in ('profiles.json', 'b3_state5_policy.py'):
            if not (backup/f.name).exists():
                shutil.copy2(f,backup/f.name)
            assert digest(f) == digest(backup/f.name)
        elif f.name in ('catalog.py','runner.py'):
            shutil.copy2(f,trial/f.name)
        elif f.name != '__pycache__' and not (trial/f.name).exists():
            (trial/f.name).symlink_to(f, target_is_directory=f.is_dir())
    shutil.copy2(work/'b3_state5_policy.py',trial/'b3_state5_policy.py')
    (trial/'profiles.json').write_text(json.dumps(table,ensure_ascii=False,indent=2)+'\n')
    return dict(key=NEW,sha256=lock['weight'],version=table[NEW]['version'],total=len(table),
                changed_fields=sorted(k for k,v in table[NEW].items() if template.get(k)!=v),
                old_adapter=base['adapter'],adapter=digest(trial/'b3_state5_policy.py'),
                runner=digest(station/'runner.py'),before=base['profiles'],after=digest(trial/'profiles.json'))
