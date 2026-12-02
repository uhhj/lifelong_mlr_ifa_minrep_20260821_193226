"""Build an additional, pinned choice without altering the other console routes."""
import copy
import hashlib
import json
from pathlib import Path
import sys

KEY='B1-ode74-relative-20261202'
PREVIOUS='B1-ode50-spatial-20261201'
HEAD='7c73528e1877ee20eb89f8ecc2de3a71b1f21bc59e7de394613768649e611f01'
BASE='2985d4582e076d6c7ebc6b49fee5528bb6f64571ce49a8b2aa71eb8015d3610e'
MANIFEST='7419b019b5efb4c6cd7ae2829a97d6ca5d1063178faa41b5533dec0c936e7205'
MODULES=('relative_policy.py','relative_station_ik.py','relative_ode_trial.py')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()
def read(path):
    return json.loads(path.read_bytes())
def write(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
def edit(src,old,new):
    assert src.count(old)==1,old
    return src.replace(old,new)

def prepare(stage,live):
    assert stage!=live and stage.parent==live.parent
    work=live.parent;diag=work/'offline_diagnostics'
    parent=diag/'b1_spatial74_20261202';fit=diag/'b1_relative_action74_20261202'
    inventory=read(live/'profiles.json')
    assert KEY not in inventory
    old=inventory[PREVIOUS]; cfg=copy.deepcopy(old)
    align=cfg['alignment']
    assert sha(fit/'relative.pt')==HEAD and sha(parent/'run/epoch_50.pt')==BASE and sha(parent/'manifest.json')==MANIFEST
    assert sha(fit/'relative_policy.py')==sha(stage/'relative_policy.py')=='606a144bfb5d1e4aa65190390ea27a7021ffb2cc4829a650f7efc1004cae935a'
    assert sha(stage/'spatial_policy.py')==sha(parent/'spatial_policy.py')==align['spatial_code_sha256']
    align['relative']=dict(checkpoint=str((fit/'relative.pt').relative_to(work)),sha256=HEAD,
      axes_base_xy=read(diag/'b1_direction_sampling_20261129/coverage.json')['axes_base_xy'])
    align['station_files'].update({name:sha(stage/name) for name in MODULES})
    align['base_sha256']=BASE
    bundle=hashlib.sha256(json.dumps(align,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
    cfg.update(version='12-02 相对位置纠偏（74条）',checkpoint=str((parent/'run/epoch_50.pt').relative_to(work)),
               dataset=str((parent/'ode_cache').relative_to(work)),sha256=bundle,updates=25200,manifest=MANIFEST,
               adapter=str((live/'relative_ode_trial.py').relative_to(work)))
    assert cfg['end_mode']=='stop' and align['spatial_envelope']==old['alignment']['spatial_envelope']
    write(stage/'profiles.install.json',{**inventory,KEY:cfg})
    write(stage/'profiles.json',{**inventory,KEY:dict(cfg,adapter=str((stage/'relative_ode_trial.py').relative_to(work)))})
    code=(live/'runner.py').read_text()
    code=edit(code,"        if profile['sha256'] == SPATIAL_BUNDLE:",
        "        if profile['sha256'] == RELATIVE_BUNDLE:\n            from relative_ode_trial import RelativeTrial\n"
        "            return RelativeTrial(profile)\n        if profile['sha256'] == SPATIAL_BUNDLE:")
    mark='B1_SPATIAL_GRIP: SPATIAL_BUNDLE}'
    code=edit(code,mark,'B1_SPATIAL_GRIP: SPATIAL_BUNDLE, B1_RELATIVE_GRIP: RELATIVE_BUNDLE}')
    code=edit(code,'FIXED_B1_PROFILES = {',f'B1_RELATIVE_GRIP = {KEY!r}\nRELATIVE_BUNDLE = {bundle!r}\nFIXED_B1_PROFILES = {{')
    code=edit(code,'if task == B1_SPATIAL_GRIP:', 'if task in (B1_SPATIAL_GRIP, B1_RELATIVE_GRIP):')
    code=edit(code,"if profile and profile.get('sha256') == SPATIAL_BUNDLE:",
              "if profile and profile.get('sha256') in (SPATIAL_BUNDLE, RELATIVE_BUNDLE):")
    code=edit(code,'task in (B1_WRIST_GRIP, B1_SPATIAL_GRIP) and not height_only',
              'task in (B1_WRIST_GRIP, B1_SPATIAL_GRIP, B1_RELATIVE_GRIP) and not height_only')
    old_env='pass_fds=(b.fileno(),),env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")'
    code=edit(code,old_env,old_env[:-1]+', **({"OPENBLAS_NUM_THREADS":"1"} if task==B1_RELATIVE_GRIP else {}))')
    compile(code,'runner.py','exec')
    (stage/'runner.py').write_text(code)
    write(stage/'source.json',{n:sha(live/n) for n in ('profiles.json','runner.py','desktop.py')})
    print(KEY,bundle,flush=True)

if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
