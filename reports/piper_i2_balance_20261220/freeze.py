"""Freeze one development choice prior to using the held demonstration split."""
from origin import *
import selection,audit_rank
from field import weights
def verify_sources():
    rows={}
    for p in sorted(DEST.glob('*_plan.json')):
        r=json.loads(p.read_bytes())
        assert r['baseline']==BASE_SHA and r['jaw']==JAW_HASH
        assert r['steps']==1800 and r['interval']==120 and r['unmodified']
        assert all(sha(DEST/k)==v for k,v in r['source'].items())
        for n,c in r['plans'].items():
            assert n not in rows
            rows[n]=p.stem
            f=result(n+'_done')
            assert f['config']==c and f['steps']==1800 and f['station_ok']
            assert sha(DEST/(n+'_best.pt'))==f['weight']
            g=result(n+'_field')
            assert g['station_ok'] and g['name']==n and g['step']==f['best']['step'] and g['total']==1832
            assert g['base']==BASE_SHA and g['source']==sha(DEST/'field.py')
    return rows
def freeze(name):
    begin(False)
    assert not (DEST/'locked.json').exists()
    families=verify_sources()
    options=audit_rank.rank()
    assert set(a['name']for a in options)==set(families)|{'aligned'}
    ck=weights(name)
    d=result(name+'_done')
    ref=result(name+'_field')
    assert len(ref['caches'])==6
    assert verify()
    write('locked',dict(choice=name,head=d['weight'],step=ck['step'],mode=ck['mode'],jaw=JAW_HASH,base=BASE_SHA,
        selection='development replay and original validation only',fields={r['name']:sha(DEST/(r['name']+'_field.json'))for r in options},
        observed=len(options)-1,sources=families,scorecard=sha(DEST/'selection.py'),audit=sha(DEST/'audit_rank.py'),order=[r['name']for r in options],station_ok=True,at=clock()))
    print('PASS FREEZE',name,d['weight'],len(options)-1,flush=True)
if __name__=='__main__':freeze(sys.argv[1])
