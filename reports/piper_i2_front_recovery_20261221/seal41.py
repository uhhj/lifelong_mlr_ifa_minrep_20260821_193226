"""Offline pre-registration for held-out scoring. Training and field replay remain separate."""
from proposal41 import *
from datetime import datetime,timezone
def manifest():
    cfg=best()
    out=[cfg[k]+'.pt'for k in ['arm','recovery','calibration']]
    out+=['tracking.npz','origin.npz','projection.npz']
    out+=[k+'41.py'for k in ['common','dataset','sensor','archive','front','eyes','project','fit','context','policy','paired','exit',
        'track','motion','proposal','recovery','engine','replay','score','seal']]
    sig={k:sha(D/k)for k in sorted(out)}
    return dict(config=cfg,files=sig,base=get('audit'),private_bundle=hashlib.sha256(json.dumps(sig,sort_keys=True).encode()).hexdigest(),
        gain_selection='1.5 after release sensitivity on validation data and field development records',
        timing='same 30 second setting',inference='MLR+IFA E15 Quiet 2100 plus a causal front readout',training=50,validation=8,test=8)
if __name__=='__main__':
    assert not(D/'demo_test.npz').exists()
    assert not(D/'selection.json').exists()
    assert audit()==get('audit')
    assert (D/'engine.log').read_text().endswith('COMPLETE\n')
    s=manifest()
    save('selection',dict(**s,utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds')))
    emit('SEALED',s['config'],s['private_bundle'])
