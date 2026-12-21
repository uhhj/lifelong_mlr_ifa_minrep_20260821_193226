"""Build an isolated station copy and preserve all previously installed entries."""
from pathlib import Path
import json, hashlib, sys, shutil, os
ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent.parent
BASE=ROOT.parent/'i2_e15_ready_20261218'
TRAIN=ROOT.parent/'i2_balance_20261220'
BUNDLE=ROOT.parent/'i2_stage4_pick_20261221'
ID='I2-MLR-IFA-E15-Steady1440-SettleHeld-Sustain1560-JointView900-20261221'
PARENT_ID='I2-MLR-IFA-E15-Steady1440-SettleHeld-Sustain1560-Retain15-20261221'
PREVIOUS='I2-MLR-IFA-E15-Steady1440-Sustain1560-A23-Retain15-20261220'
SUSTAIN='I2-MLR-IFA-E15-Sustain1560-A23-20261220'
STEADY='I2-MLR-IFA-E15-Steady1440-A23-20261220'
REF='I2-MLR-IFA-E15-A23-20261218'
E1='I2-MLR-IFA-E10-Inc1-20261217'
E100='I2-MLR-IFA-E10-Inc100-20261217'
M7='I2-Drawer-J35-E03-M7-5-30-20261217'
EXPECT='5952c7579e2cbf429d1a7272a87e77e383500ca455b74975177a5a66fdc47f74'
HEAD='051e009a5d1ebaa1b63da4834f5dd6980141841947b421dff111ea08083d8436'
BEST='c6123ac107b4b076cf38e87ee0b2c1cbb03caf3bddf5231c0b180284e33a08af'
PARENT='eefe50258075ce058e58ccdf6c5c9aca25926810ff5f5f56dc1ffe5581001b57'
REG='profiles.json'
PROOF='verified-'+ID+'.json'
MODULE='jointview_predictor.py'
RUN='runner.py'
FILES=(MODULE,PROOF,RUN,REG)
TITLE='JointView 900 · Steady 1440 + Settle-Held + Sustain 1560 · 5/30/55 mm · 30 s'
ROUTE="""    if profile.get('arm_adapter') == 'steady_settle_held_sustain_jointview':
        from jointview_predictor import JointView
        return JointView(profile)
"""
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1048576),b''):h.update(x)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def record(p,x):
    with p.open('x',encoding='utf-8') as f:
        f.write(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def all_hash(s):
    return {str(p.relative_to(s)):digest(p) for p in sorted(s.rglob('*'))
            if p.is_file() and p.suffix in ('.py','.json') and '__pycache__' not in p.parts}
MANIFEST='b64f731f013d62d50d04562bee7af395aae73e4850b012ac2de22ecff7df898e'
def patched(original):
    a='            if reductions:\n                row["tracking_reductions"]=reductions'
    b="""            except ValueError as exc:
                if self.i1_pika_usb17 and self.profile.get('pick4') and str(exc)=='Pika 实测开度超出绝对范围':
                    # In-memory references only. No I/O or additional sampling before STOP.
                    self.target_fault=dict(event='pika_feedback_range', mono_ns=now, stamp=stamp,
                        previous_sent=self.previous, measured_at_send=measured, measured_at_send_ns=measured_ns,
                        width_mm=measured[6], gripper_at_image=msg.get('gripper_at_image'), prediction=msg['p'],
                        detail=str(exc))
                raise
"""
    c="if was_active and i1_pika_usb17 and profile.get('wrist_approach'):"
    e="if was_active and i1_pika_usb17 and (profile.get('wrist_approach') or profile.get('pick4')):"
    assert original.count(a)==1 and original.count(c)==1
    src=original.replace(a,b+a).replace(c,e)
    needle='def load_policy(profile):\n'
    assert src.count(needle)==1 and src.replace(b,'').replace(e,c)==original
    return src.replace(needle,needle+ROUTE)
def check_base(s):
    assert __debug__ and s.parent==WORK
    ref=read(s/REG)[PARENT_ID]
    assert digest(BUNDLE/'candidate.json')==MANIFEST
    bundle=read(BUNDLE/'candidate.json')
    assert bundle['selected']=='jointview_0900' and digest(BUNDLE/'jointview_0900.pt')==bundle['weights']
    assert bundle['settings']==dict(close=5,cube=30,open=55,duration=30,transport='pika_usb17')
    assert ref['arm_adapter']=='steady_settle_held_sustain'
    assert ref['family']=='MLR+IFA' and ref['task']=='I2' and ref['task_index']==3
    assert ref['predictor']=='mlr_ifa10' and ref['execution_mode']=='i1_native_can'
    assert ref['gripper_transport']=='pika_usb17' and ref['incremental_i2']['parent']==digest(WORK/ref['incremental_i2']['base'])
    assert [ref['gripper_close_mm'],ref['field_m6']['cube_mm'],ref['gripper_open_mm'],ref['duration']]==[5,30,55,30]
    assert ref['approach']['step']==1440 and ref['retain_step']['epoch']==15 and ref['jaw_step']['model']=='A23'
    assert read(BASE/'push_selection.json')['epoch']==13 and ref['jaw_step']['sha256']==HEAD
    assert all(digest(WORK/ref['cube_m3']['path']/k)==v for k,v in ref['cube_m3']['sha256'].items())
    assert ref['sha256']==EXPECT==digest(WORK/ref['checkpoint'])
    assert all(digest(BUNDLE/n)==h for n,h in bundle['sources'].items())
    found={'sustain_offline.pt':ref['sha256']}
    for field in ('approach','retain_step','jaw_step','settle_transition','settle_held'):
        p=WORK/ref[field]['path']
        assert digest(p)==ref[field]['sha256']
        found[p.name]=ref[field]['sha256']
    assert found==bundle['prefix']
    def asset(name,key):
        p=BUNDLE/bundle[name]
        assert digest(p)==bundle[key]
        return dict(path=str(p.relative_to(WORK)),sha256=bundle[key])
    cfg=dict(model='JointView',step=900,weights=bundle['weights'],stream=asset('stream_file','stream'),
             projection=asset('projector','projection'))
    return dict(ref,version=TITLE,arm_adapter='steady_settle_held_sustain_jointview',pick4=cfg)
def check_entry(s):
    old=read(ROOT/'backup'/REG)
    data=read(s/REG)
    assert list(data)==[*old,ID] and all(data[k]==v for k,v in old.items())
    assert [k for k,r in old.items() if 'arm_adapter' in r]==[SUSTAIN,PREVIOUS,PARENT_ID]
    assert data[ID]==check_base(s) and sum(p['version']==TITLE for p in data.values())==1
    assert {k for k in data[ID] if data[ID][k]!=old[PARENT_ID].get(k)}=={'version','arm_adapter','pick4'}
    assert (s/RUN).read_text()==patched((ROOT/'backup'/RUN).read_text())
    assert digest(s/MODULE)==digest(ROOT/MODULE)
    return len(data)
def stage(s,v):
    assert s.parent==v.parent==WORK and s!=v and not v.exists()
    assert s.name=='piper_test_console_pika_b1_full_v1' and v.name=='.stage_i2_jointview_20261221'
    hashes=all_hash(s)
    assert hashes==read(ROOT/'before.json') and len(hashes)==203
    assert hashes[REG]=='722a175bed6b85c6d9a9ed260f807c667e4cf78861a68a49033c276157a82f2f'
    assert hashes[RUN]=='35310b2f33b02803848fdb900863321d101c30b50647841cd7e3f1b0d821aa79'
    old=read(s/REG)
    assert ID not in old and not (s/PROOF).exists() and len(old)==47 and not (s/MODULE).exists()
    assert not any(q.is_symlink() for q in s.rglob('*'))
    p=check_base(s)
    backup=ROOT/'backup'
    backup.mkdir(mode=0o700)
    for name in (REG,RUN):
        shutil.copy2(s/name,backup/name)
        assert digest(backup/name)==hashes[name]
    shutil.copytree(s,v,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    fragment=json.dumps({ID:p},ensure_ascii=False,allow_nan=False,indent=2).strip()[1:-1].strip('\n')
    txt=(s/REG).read_text().rstrip()
    assert txt.endswith('}')
    (v/REG).write_text(txt[:-1].rstrip()+',\n'+fragment+'\n}\n',encoding='utf-8')
    shutil.copy2(ROOT/MODULE,v/MODULE)
    needle='def load_policy(profile):\n'
    src=(s/RUN).read_text()
    assert src.count(needle)==1
    (v/RUN).write_text(patched(src))
    for k in (MODULE,RUN):compile((v/k).read_text(),k,'exec')
    n=check_entry(v)
    assert all_hash(v)=={**hashes,**{k:digest(v/k)for k in (REG,RUN,MODULE)}} and all_hash(s)==hashes
    record(ROOT/'stage.json',dict(count=n,old=len(old),bundle=MANIFEST,sha256=EXPECT,jaw=HEAD,step=1560,
        before=hashes[REG],registry=digest(v/REG),source=digest(Path(__file__))))
    print('staged',n,p['version'])
if __name__=='__main__':stage(*[Path(x).resolve() for x in sys.argv[1:]])
