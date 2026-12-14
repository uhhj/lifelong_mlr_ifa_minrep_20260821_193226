"""Collect completed offline checks for the separate candidate console."""
from pathlib import Path
from build import ROOT,stage_path,KEY,OLD,save,sha
import json,sys
def read(p):return json.loads(p.read_bytes())
def finalize(station):
    s=stage_path(station)
    hashes=read(ROOT/'stage_manifest.json')
    assert all(sha(station/n)==h for n,h in hashes['old'].items())
    assert all(sha(s/n)==h for n,h in hashes['candidate'].items())
    base=read(station/'profiles.json')
    profiles=read(s/'profiles.json')
    profile=profiles.pop(KEY)
    assert profiles==base
    assert [profile[k] for k in ['gripper_close_mm','gripper_open_mm','gripper_transport']]==[15,55,'pika_usb17']
    assert sha(station.parent/profile['checkpoint'])==profile['sha256']
    assert sha(s/'wrist_approach/wrist.npz')==profile['wrist_sha256']
    field=read(ROOT/'replay.json')
    metric=read(ROOT/'metrics.json')
    demos=read(ROOT/'scheduled.json')
    fb=read(ROOT/'feedback.json')
    assert len(demos)==8 and sum(z['count'] for z in demos)==1478
    assert not any(z['retries'] or z['jaw_differences'] for z in demos)
    assert len(field)==7 and sum(z['n'] for z in field)==1373
    assert all(z['recursive_error'] is None and z['post_max']==0 for z in field)
    assert all(k[1] in (15,55) for z in field for k in z['goals'])
    assert field[3]['goals']==[[1,55],[66,15],[113,55],[170,15],[237,55]]
    assert field[3]['retry']==[129]
    flips=[k for k in field[2]['blocks'] if 89<=k['steps'][0]<=133]
    assert len(flips)==7 and all(k['actual'][0]<0<k['new'][0] for k in flips)
    assert metric['train_episodes']==50 and metric['sha']==profile['wrist_sha256']
    assert fb['terminal']['usb_mm']<0 and fb['synthetic']['preserved_mm']<0
    rep=dict(profile=KEY,backend='cuda_archive',sha256=profile['sha256'],residual_sha256=profile['residual_sha256'],
             wrist_sha256=profile['wrist_sha256'],runner_sha256=sha(s/'runner.py'),gripper_transport='Pika USB 0x17',
             intent_target_mm=[55,15,15,55],native_can_offline_verified=True,
             windows=[dict(z,windows=z['count']) for z in demos],
             field=[{k:v for k,v in z.items() if k!='blocks'}for z in field])
    out=s/('verified-'+KEY+'.json')
    save(out,rep)
    assert read(out)==rep
    summary=dict(report=sha(out),code={f.name:sha(f) for f in ROOT.glob('*.py')},active_unchanged=True,staged_verified=True)
    save(ROOT/'complete.json',summary)
    print('separate offline candidate complete')
if __name__=='__main__':finalize(Path(sys.argv[1]))
