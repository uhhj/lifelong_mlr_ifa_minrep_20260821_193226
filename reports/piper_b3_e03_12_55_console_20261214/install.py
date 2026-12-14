"""Publish the checked new profile locally. Preserve original profiles and code."""
from prepare import BASE,KEY,NAME,REPORT,read,sha,save,Path,sys
import os,shutil,tempfile

def replace(src,dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent,delete=False) as fp:
        tmp=Path(fp.name)
        with src.open('rb') as stream:shutil.copyfileobj(stream,fp)
        fp.flush()
        os.fsync(fp.fileno())
    shutil.copymode(src,tmp)
    assert sha(src)==sha(tmp)
    os.replace(tmp,dst)

def install(station,stage,out):
    hashes=read(out/'original.json')
    original=read(station/'profiles.json')
    new=read(stage/'profiles.json')
    v=read(out/REPORT)
    assert sha(station/'profiles.json')==hashes['profiles']
    assert sha(stage/'profiles.json')==hashes['staged']
    assert new=={**original,KEY:dict(original[BASE],version=NAME,gripper_close_mm=12)}
    assert KEY not in original and not (station/REPORT).exists() and not (station/REPORT).is_symlink()
    assert all(sha(station/f)==h==sha(stage/f) for f,h in hashes['unchanged'].items())
    assert sha(station.parent/new[KEY]['checkpoint'])==new[KEY]['sha256']==v['sha256']
    assert v['profile']==KEY and v==read(stage/REPORT) and v['intent_target_mm']==[55,12,12,55]
    assert v['native_can_offline_verified'] and v['reset_tests'] and v['branch_state_dicts_equal']
    assert not any(v[k+'_mismatches'] for k in ('class','width','stage'))
    assert len(v['windows'])==8 and sum(x['windows'] for x in v['windows'])==1478
    assert len(v['field'])==4 and sum(x['steps'] for x in v['field'])==581
    newest=read(out/'recent.json')
    assert sum(x['steps'] for x in newest)==963 and all(x['identical_intents'] for x in newest)
    assert read(out/'ui_check.json')['selected']==KEY and read(out/'ui_check.json')['mode']=='idle'
    broker=read(out/'broker.json')
    src=station/'pika_usb17.py'
    patched=stage/src.name
    assert sha(src)==broker['original'] and sha(patched)==broker['candidate']
    assert sha(station/'pika_vendor/pika/gripper.py')==broker['encoder']
    wire=read(out/'wire.json')
    assert abs(wire['packets']['12']['width_mm']-12)<.02 and wire['readonly_writes']==0
    assert all(wire['packets'][str(k)]['hex'].startswith('17') for k in [12,15,30,50,55,60,70])
    saved=out/'previous_pika_usb17.py'
    assert not saved.exists()
    shutil.copy2(src,saved)
    assert sha(saved)==broker['original']
    backup=out/'previous_profiles.json'
    assert not backup.exists()
    shutil.copy2(station/'profiles.json',backup)
    assert sha(backup)==hashes['profiles']
    try:
        replace(patched,src)
        assert sha(src)==broker['candidate']
        replace(stage/REPORT,station/REPORT)
        assert sha(station/'profiles.json')==hashes['profiles']
        replace(stage/'profiles.json',station/'profiles.json')
        assert sha(station/'profiles.json')==hashes['staged']
        assert all(sha(station/f)==h for f,h in hashes['unchanged'].items())
        receipt=dict(profile=KEY,version=NAME,sha256=new[KEY]['sha256'],total=len(new),previous=len(original),
             old_profiles_sha=sha(backup),profiles_sha=sha(station/'profiles.json'),report_sha=sha(station/REPORT),
             source_count=len(hashes['unchanged']),other_sources_unchanged=True,broker=broker,changed_fields=['version','gripper_close_mm'])
        save(out/'installed.json',receipt)
        print(receipt)
    except Exception:
        if sha(src)==broker['candidate']:replace(saved,src)
        if sha(station/'profiles.json')==hashes['staged']:replace(backup,station/'profiles.json')
        if (station/REPORT).exists() and sha(station/REPORT)==sha(stage/REPORT) and sha(station/'profiles.json')==hashes['profiles']:
            (station/REPORT).unlink()
        raise

if __name__=='__main__':install(*map(Path,sys.argv[1:4]))
