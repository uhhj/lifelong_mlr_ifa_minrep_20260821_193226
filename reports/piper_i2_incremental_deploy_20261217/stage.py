"""Create a sibling preview build. Do not change an existing profile."""
import hashlib,json,sys,shutil,difflib,os
from pathlib import Path
B=Path(__file__).resolve().parent
PRE=B.parent/'mlr_ifa_b1_i1_drawer_20261214'
INC=B.parent/'incremental_i2_original_20261217'
OLD='I2-Drawer-J35-E03-M7-5-30-20261217'
KEYS={e:f'I2-MLR-IFA-E10-Inc{e}-20261217' for e in (1,100)}
PIN={"profiles.json":"1f126939b17520ae25c2726388e79365c0f40f80a04d08f293b1e4f0dba75cb1","desktop.py":"adb6fa5c5d992cdd5d4aa95052bbb92ba79ead67f5653dacdfe39ce468bce203","runner.py":"ed6d0d3bb9c790b8f1f75eaf8a39079eeda77501d5d230bb8830aac0db7704c9","i2_cube_m3.py":"1e50071d0654230b72c0c8e8b48fa69385fcd76e375ea35265c99c301de507ab","i2_m6_motion.py":"db26455b3e118bc67a59ec542e37afc40de6cadb259b74a763b85900a187d88c","mlr_ifa_policy.py":"b9f49ef8b8973534a794a42cb51741cc7c3d43334cbb82ed0965029379745f0f"}
FILES=['i2_incremental.py','runner.py','desktop.py','profiles.json']
def proof(k):return 'verified-'+k+'.json'
def read(p):return json.loads(p.read_bytes())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sub(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)
def build(s,v):
    assert s.parent==v.parent and not v.exists() and not (s/FILES[0]).exists()
    assert all(sha(s/f)==h for f,h in PIN.items())
    parent=sha(PRE/'ep009.pt')
    m=read(INC/'done.json')
    audit=read(INC/'final_audit.json')
    assert parent==m['parent']=='ea590e31fb1186788286cec6d23324e1945d946e99bfc5f6b6de0457a215e1d5'
    assert m['updates']==45700 and m['epoch_i2']==1 and audit['max_error']==0
    ps=read(s/'profiles.json')
    old=ps[OLD]
    assert all(sha(s.parent/old['cube_m3']['path']/k)==h for k,h in old['cube_m3']['sha256'].items())
    for epoch,key in KEYS.items():
        assert key not in ps and not (s/proof(key)).exists()
        cp=INC/f'epoch{epoch:03d}.pt'
        assert sha(cp)=={1:'c38d6ad4e8b37e6254301f9d95c2500304b8ae3f370cbeff1904537962c0cf76',100:m['final']}[epoch]
        common={n:old[n] for n in ('task','label','execution_mode','fps','end_mode','recorded_start_range',
                  'field_m6','cube_m3','gripper_transport','gripper_close_mm','gripper_open_mm')}
        ps[key]=dict(**common,version=f'E10 → I2 增量第 {epoch} 轮 · 5/30/55 mm · 30 s',family='MLR+IFA',
            duration=30,predictor='mlr_ifa10',task_index=3,epoch=epoch,updates=457*epoch,
            instruction=read(INC/'encoder.json')['prompt'],representation='joint_delta',
            checkpoint=str(cp.relative_to(s.parent)),sha256=sha(cp),config_sha256=sha(PRE/'run_config.json'),
            incremental_i2=dict(base=str((PRE/'ep009.pt').relative_to(s.parent)),parent=parent))
    shutil.copytree(s,v,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copy2(B/FILES[0],v/FILES[0])
    write(v/'profiles.json',ps)
    diff=''
    for name in ['runner.py','desktop.py']:
        orig=(s/name).read_text()
        if name=='runner.py':
            new=sub(orig,'def load_policy(profile):',"""def load_policy(profile):
    if 'incremental_i2' in profile:
        from i2_incremental import I2Incremental
        return I2Incremental(profile)""")
            new=sub(new,"and profile['task'] in ('B1','I1','B3') and i1_pika_usb17)",
              "and (profile['task'] in ('B1','I1','B3') or 'incremental_i2' in profile) and i1_pika_usb17)")
            new=sub(new,"if self.i1_pika_usb17 and 'field_m5' in profile:",
              "if self.i1_pika_usb17 and ('field_m5' in profile or 'incremental_i2' in profile):")
        else:
            before='            self.detail.set(f"{transport} · '
            new=sub(orig,before,"            if 'incremental_i2' in self.profile:\n                name=f\"E10 → I2 增量第 {self.profile['epoch']} 轮\"\n"+before)
        (v/name).write_text(new)
        diff+=''.join(difflib.unified_diff(orig.splitlines(True),new.splitlines(True),'a/'+name,'b/'+name,n=2))
    for f in FILES[:-1]:compile((v/f).read_text(),f,'exec')
    (B/'changes.patch').write_text(diff)
    write(B/'staged.json',{k:sha(v/k)for k in FILES})
    print(KEYS)
if __name__=='__main__':build(*map(Path,sys.argv[1:]))
