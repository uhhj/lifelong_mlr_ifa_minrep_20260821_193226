"""Joint development ranking, stability checks and checkpoint lock.
Trial data informed the diagnostic design. No test episode is used here.
"""
import compare_families as rank
from lineage import *
FAMILIES=rank.FAMILIES+['transition']
def compare_all():
    prep(False)
    rank.FAMILIES[:]=FAMILIES
    fam=rank.plans()
    table=rank.run(['rail',*fam])
    index={}
    for k,r in table.items():
        f=fam.get(k,'baseline')
        n=val(('local' if k=='rail'else k)+'_series_private')
        v=np.array(n['curves'][3])
        a,b=n['profiles'][3]['windows']['slip']
        i=1 if k=='rail'else 11
        motion=np.linalg.norm(v[a:b,i:i+3],axis=1)
        peak=float(motion.max())
        p90=float(np.percentile(motion,90))
        tail=.045*peak+.065*p90
        # The original cost is retained separately so that the effect
        # of adding tail risk remains visible to the reader.
        r['tail']=dict(peak=peak,p90=p90,cost=tail)
        r['total']=r['cost']+tail
        if k=='rail':continue
        plan=val(f+'_plan');v=val(k+'_done')
        assert v['config']==plan['plans'][k]
        assert v['weight']==sha(OUT/(k+'_best.pt'))
        assert v['baseline']==DIGEST and v['jaw']==JAW_HASH and v['init']=='baseline'
        assert v['steps']==plan['steps']==1800
        assert val(k+'_replay')['weight']==v['weight']==val(k+'_multi')['weight']
        assert all(a['baseline_exact']and a['same_jaw'] for a in val(k+'_replay')['outputs'])
        h=val(k+'_history')
        assert len(h)==15 and v['best']==min(h,key=lambda w:w['score']) and h[-1]['step']==1800
        assert val(f+'_winner')['scores'][k]['weight']==v['weight']
        index[k]=dict(step=v['best']['step'],score=v['best']['score'],family=f,profile=v['config']['mode'],
             weight=v['weight'],updates=v['steps'],mib=v['peak_mib'],smoke=True,at=v['at'],
             trace=sha(OUT/(k+'_history.json')))
    for f in FAMILIES:
        plan=val(f+'_plan')
        assert all(sha(OUT/k)==v for k,v in plan['source'].items())
        assert plan['unmodified']and val(f+'_winner')['station_ok']
    order=sorted(table,key=lambda n:table[n]['total'])
    cost=sorted(table,key=lambda n:table[n]['cost'])
    assert clean()
    save('development',dict(rows=table,index=index,order=order,before=cost,code=sha(Path(__file__)),station_ok=True,at=clock()))
    print('PASS',[(k,rnd(table[k]['total'],4))for k in order[:12]],flush=True)
def lock(name):
    prep(False)
    case=val('development')
    assert case['order'][0]==name
    item=case['rows'][name]
    assert sha(OUT/(name+'_best.pt'))==item['weight'] and clean()
    assert not (OUT/'locked.json').exists()
    save('locked',dict(choice=name,head=item['weight'],step=item['step'],parent=DIGEST,
          objective=case['code'],development=sha(OUT/'development.json'),at=clock(),station_ok=True))
    print('PASS LOCK',name,item['step'],flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:compare_all()
    else:lock(sys.argv[1])
