"""Add a separately selectable B1 version to the existing policy station."""
import copy
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys

from old_deploy import edit, read, replace, sha, write

KEY = 'B1-ode74-small-face-20261202'
PARENT = 'B1-ode74-shared-wrist-20261202'
LABEL = '12-02 腕部小木面起步纠偏（74条）'
MODULES = ('small_face_station.py', 'small_face.py')
EVIDENCE = f'verified-{KEY}.json'


def prepare(stage, live):
    prior = read(live/'profiles.json')
    assert KEY not in prior
    p = copy.deepcopy(prior[PARENT])
    assert p['sha256'] == '6a063d17a97b15821d8008fc33be3f11bea290be80255ecef17d1c3179e6f7ca'
    for name in MODULES:
        p['alignment']['station_files'][name] = sha(stage/name)
    fingerprint = hashlib.sha256(json.dumps(p['alignment'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    p.update(version=LABEL, sha256=fingerprint, adapter=str((live/MODULES[0]).relative_to(live.parent)))
    code = (live/'runner.py').read_text()
    code = edit(code,"        if profile['sha256'] == SHARED_BUNDLE:",
                "        if profile['sha256'] == SMALL_BUNDLE:\n            from small_face_station import SmallFaceTrial\n            return SmallFaceTrial(profile)\n        if profile['sha256'] == SHARED_BUNDLE:")
    code = edit(code,"FIXED_B1_PROFILES = {", f"B1_SMALL_GRIP = {KEY!r}\nSMALL_BUNDLE = {fingerprint!r}\nFIXED_B1_PROFILES = {{")
    code = edit(code,"B1_SHARED_GRIP: SHARED_BUNDLE}", "B1_SHARED_GRIP: SHARED_BUNDLE, B1_SMALL_GRIP: SMALL_BUNDLE}")
    code = edit(code,"B1_RELATIVE_GRIP, B1_SHARED_GRIP)", "B1_RELATIVE_GRIP, B1_SHARED_GRIP, B1_SMALL_GRIP)",2)
    code = edit(code,"(B1_RELATIVE_GRIP,B1_SHARED_GRIP)", "(B1_RELATIVE_GRIP,B1_SHARED_GRIP,B1_SMALL_GRIP)")
    code = edit(code,"(SPATIAL_BUNDLE, RELATIVE_BUNDLE, SHARED_BUNDLE)", "(SPATIAL_BUNDLE, RELATIVE_BUNDLE, SHARED_BUNDLE, SMALL_BUNDLE)")
    marker = '                                coupled = msg.get("grasp_alignment", {}).get("coupled_approach")'
    code = edit(code,marker,'''                                if task == B1_SMALL_GRIP and session.placement.phase == "approach":
                                    visual = msg.get("grasp_alignment") or {}
                                    source = visual.get("source")
                                    if source == "small_wrist_lateral":
                                        offset = visual["wrist_mm"]
                                        side = "右" if offset > 0 else "左"
                                        display["channels"] += f"　腕部小木面 · 木块偏{side} {abs(offset):.1f} mm · 八步横移上限 4 mm"
                                    elif source == "unknown":
                                        display["channels"] += "　木块位置未确认 · 六轴原位保持"
                                        if not state.active and display["ready"]:
                                            display["text"] = "六轴预测为原位保持，等待木块定位"
''' + marker)
    compile(code,'runner.py','exec')
    (stage/'runner.py').write_text(code)
    write(stage/'catalog.install.json',{**prior,KEY:p})
    write(stage/'profiles.json',{**prior,KEY:dict(p,adapter=str((stage/MODULES[0]).relative_to(live.parent)))})
    write(stage/'inputs.sha.json',{name:sha(live/name) for name in ('runner.py','profiles.json','desktop.py')})
    print('prepared', fingerprint)


def install(stage,live):
    p = read(stage/'catalog.install.json')[KEY]
    evidence = read(stage/EVIDENCE)
    assert evidence['profile']==KEY and evidence['sha256']==p['sha256'] and evidence['accepted']
    assert len(evidence['windows']) >= 3 and all(r['virtual_closes']==0 for r in evidence['sessions'])
    guard = read(stage/'shared_guard_check.json')
    assert guard['preview_sends']==guard['low_target_sends']==0 and guard['gripper_intent_blocked']
    baseline = read(stage/'original_guards.json')['files']
    original = {name:value for name,value in baseline.items() if name not in ('runner.py','profiles.json')}
    parent_receipt = read(stage/'parent_receipt.json')
    assert parent_receipt['profile']==PARENT and parent_receipt['sha256']==read(live/'profiles.json')[PARENT]['sha256']
    before = read(stage/'inputs.sha.json')
    extras = (*MODULES,EVIDENCE)
    with (live.parent.parent/'synchronized_capture/recorder.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for name,expected in {**parent_receipt['installed'],**original}.items():
            assert sha(live/name)==expected, name
        for name,expected in before.items():
            assert sha(live/name)==expected, name
        prior = read(live/'profiles.json')
        assert all(not (live/name).exists() for name in extras)
        assert read(stage/'catalog.install.json')=={**prior,KEY:p} and KEY not in prior
        for name,expected in p['alignment']['station_files'].items():
            assert sha((stage if name in MODULES else live)/name)==expected, name
        for name in ('manifest','checkpoint','start_range','duration','end_mode'):
            assert p[name]==prior[PARENT][name]
        assert p['end_mode']=='stop' and p['alignment']['spatial_envelope']==prior[PARENT]['alignment']['spatial_envelope']
        assert sha(live.parent/p['checkpoint'])==p['alignment']['base_sha256']
        assert sha(live.parent/p['alignment']['relative']['checkpoint'])==p['alignment']['relative']['sha256']
        backup=live.parent/'offline_diagnostics'/('before_small_face_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
        backup.mkdir(mode=0o700)
        for name in ('profiles.json','runner.py'):
            shutil.copy2(live/name,backup/name)
        try:
            for name in (*extras,'runner.py','profiles.json'):
                replace(stage/('catalog.install.json' if name=='profiles.json' else name),live/name)
        except BaseException:
            for name in ('profiles.json','runner.py'):
                replace(backup/name,live/name)
            for name in extras:
                (live/name).unlink(missing_ok=True)
            raise
        write(stage/'receipt.json',dict(profile=KEY,sha256=p['sha256'],version=LABEL,prior_choices=len(prior),
              rollback=backup.name,files={name:sha(live/name) for name in (*extras,'runner.py','profiles.json','desktop.py')},
              safety_files=original))
        print('installed',LABEL,p['sha256'])


if __name__=='__main__':
    stage, live = [Path(p).resolve() for p in sys.argv[2:]]
    assert stage != live and stage.parent == live.parent
    {'prepare':prepare,'install':install}[sys.argv[1]](stage,live)
