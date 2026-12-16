"""Read-only I2 checkpoint and ownership audit. Run with the training directory as cwd."""
from pathlib import Path
from hashlib import sha256
import json,torch
D=Path.cwd()
def read(p):return json.loads(p.read_bytes())
def sig(p):
    h=sha256()
    with p.open('rb') as f:
        for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
    return h.hexdigest()
def compare():
    before=D/'post/OBS/ema_035.pt'
    after=D/'post/delay/ema_003.pt'
    a,b=[torch.load(p,weights_only=True,map_location='cpu') for p in (before,after)]
    assert b['config']['label_source']==sig(before)
    src=a['ema'];dst=b['ema']
    assert set(src)==set(dst)
    changed=[k for k in src if not torch.equal(src[k],dst[k])]
    assert changed and all(k.startswith('field.') for k in changed)
    return dict(changed_field=len(changed),frozen_gripper=sum(k.startswith('gripper.')for k in src),epoch_before=a['epoch'],epoch_after=b['epoch'],
        source=sig(before),target=sig(after))
def final():
    entries=read(D/'evaluation.json')
    files=[D/'variants/J/weights/ema_035.pt',D/'JP0/weights/ema_010.pt',D/'post/delay/ema_003.pt',D/'wrist/wrist.npz']
    hashes={p.name:sig(p)for p in files}
    assert hashes==entries['sha256']
    for path in ['variants/J','JP0']:
        run=D/path/'weights'
        status=read(run/'status.json')
        assert status['stage']=='complete' and status['sha']=={p.name:sig(p)for p in run.glob('ema_*.pt')}
        pre=read(D/'variants/J/preflight.json')['epoch_plan']
        for ep,row in enumerate(read(run/'history.json')):
            assert pre[ep]['rows']==row['rows'] and list(pre[ep]['count'])==list(row['batch_counts'])
    return dict(hashes=hashes,delta=compare(),obs=read(D/'post/OBS/smoke.json'),delay=read(D/'post/delay/smoke.json'),wrist=read(D/'wrist/metrics.json'),plans_verified=True)
if __name__=='__main__':
    import sys
    print(json.dumps(final() if 'final' in sys.argv else compare(),allow_nan=False))
