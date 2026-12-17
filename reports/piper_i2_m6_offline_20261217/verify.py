"""Rebuild the public aggregate from private offline replays."""
from timing import *
from freeze6 import check
from candidate import Correction,Adapt
def validation():
    r=[]
    for m in marks:
        if m['split'] not in ('val','test'):continue
        i=m['start']
        q=state[i];view=images[i:i+8]
        r.append([m['split'],brief(Correction(bank,q,view).bias),brief(Adapt(bank,q,view).bias)])
    return r
def build():
    f=rd(D/'frozen.json')
    assert check()=={k:f[k] for k in ('weights','sources')}
    comp=rd(D/'compare.json')
    timecheck=rd(D/'timing.json')
    comparison=[]
    for i,g in enumerate(comp):
        assert g['candidate']==stream(i+1,'candidate')
        assert g['base']==stream(i+1,'base')
        assert timecheck['runs'][i]==inspect(i+1)
        comparison.append(dict(base=g['base'],candidate=g['candidate'],
            ablate_y1={k:g[k]['y1']for k in ['view','direction','clean']},repair_only=g['clean'].get('repaired')))
    # Sensitivity to the effective residual angle error integral. A diagnostic
    # on the recorded timeline only. No firmware command or controller reset.
    tests=[]
    for i in [1,3]:
        rec=timecheck['runs'][i]['recorded']
        error=rec['duration']*rec['ratio']
        tests.append(dict(percent_error_reduction_for_1s_margin=brief(100*(1-(22.-rec['open'])/error)),
            simulated_onset_if_unchanged_or_reduced_25_or_50pct=[brief(rec['open']+error*(1-z)) for z in [0,.25,.5]],
            latest_open_for_1s_margin=brief(rec['open']+(22.-rec['open']-error)/(1+rec['ratio']))))
    def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
    result=dict(scope='I2 M6 OFFLINE / frozen feedback',duration=23,jaw=[5,55],opcode='0x17',
                unchanged=dict(weights=digest(f['weights']),station=digest(f['sources'])),
                episodes=f['runs'],arm=comparison,registration_check=validation(),timing=timecheck,sensitivity=tests)
    dump6('evidence.json',result)
    print('checked',len(comparison))
if __name__=='__main__':build()
