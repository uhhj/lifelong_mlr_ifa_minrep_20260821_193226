"""Install only the reviewed files, keeping the previous console and manual source."""
from build import *
def install():
    meta=read(D/'build.json')
    stage=T/meta['stage']
    assert stage.parent==T and stage.name.startswith('.i2-j35-')
    report=read(D/'tested.json')
    assert report==read(stage/PROOF)
    assert report['profile']==KEY and report['native_can_offline_verified'] and report['sha256']==params()['sha256']
    assert report['runner_sha256']==sha(stage/'runner.py') and report['adapter_sha256']==sha(stage/'i2_wrist_policy.py')
    assert len(report['windows'])==8 and sum(row['windows']for row in report['windows'])==3313
    h=read(D/'home_stage.json')
    assert h['encoded_payload_matches_demonstration'] and h['device_commands']==0
    old=read(S/'profiles.json')
    profiles=read(stage/'profiles.json')
    assert profiles==dict(old,**{KEY:params()}) and KEY not in old
    assert meta['candidate']=={k:sha(stage/k) for k in NAMES}
    assert meta['buttons']=={k:sha(D/'scripts'/k) for k in PRESETS}
    assert meta['before']=={k:sha(S/k) for k in NAMES+[PROOF]}
    assert meta['manual']=={k:sha(M/k) for k in PRESETS}
    # Stage in the destination filesystem and publish the profile last.
    queue=[(D/'scripts'/k,M/k) for k in PRESETS]+[(stage/k,S/k) for k in NAMES[:-1]+[PROOF,'profiles.json']]
    backup=D/'backup'
    backup.mkdir()
    for source,target in queue:
        if target.exists():
            shutil.copy2(target,backup/target.name)
            assert sha(target)==sha(backup/target.name)
    def put(source,target):
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False,prefix='.'+target.name) as f:
            path=Path(f.name)
        shutil.copy2(source,path)
        assert sha(path)==sha(source)
        os.replace(path,target)
    replaced=[]
    try:
        for source,target in queue:
            assert sha(target)==sha(backup/target.name)
            put(source,target)
            replaced.append(target)
        assert read(S/'profiles.json')==profiles
        for source,target in queue:assert sha(source)==sha(target)
    except BaseException:
        for target in reversed(replaced):
            previous=backup/target.name
            if previous.exists():put(previous,target)
            elif sha(target)==sha(next(a for a,b in queue if b==target)):target.unlink()
        raise
    import datetime
    outcome=dict(installed_at=datetime.datetime.now().astimezone().isoformat(),old_profiles=len(old),kept_all=True,
                 task=KEY,original={k:v for k,v in {**meta['before'],**meta['manual']}.items() if v},
                 installed={p.name:sha(p)for p in replaced})
    write(D/'installed.json',outcome)
    print(KEY,len(profiles))
if __name__=='__main__':install()
