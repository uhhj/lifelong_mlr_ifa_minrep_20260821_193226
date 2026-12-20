"""Read-only recomputation and export of aggregate evidence, no raw recordings."""
from refresh_state import *
from replay_rail import movement,aggregate
from intermediate import extend,calibrated
from select_motion import FAMILIES
from bus import JOINT_TRACKING_LIMIT
from compare_families import short
def per_record(name):
    data=val(name+'_series_private')
    rows=data['profiles']
    reports=val(name+'_replay')
    bundle=val(name+'_bundle')
    result=[];orth=0.;summary={k:[]for k in ['rail','candidate']}
    ref=ref_offsets(Recorded(5))
    for i,r in enumerate(rows):
        rec=Recorded(i)
        a=previous_cache('centered',i)
        b=cached(name,i)
        nets=dict(steady=previous_cache('baseline',i),rail=a,candidate=b)
        temp,c=book(rec,i,nets,ref)
        temp['both'].pop('steady')
        assert temp['windows']==r['windows'] and temp['both']==r['both']
        assert np.array_equal(np.array(c)[:,[0,*range(11,33)]],np.asarray(data['curves'][i]))
        assert all(torch.equal(a[t],b[t])for t in ['q','phase','logits','m5'])
        R=calibrated(jacobian(numpy(a['q'])[:,:6].astype(float))[:,:3],bundle['axis'])
        orth=max(orth,float(np.max(abs(R.transpose(0,2,1)@R-np.eye(6)))))
        item=dict(tag=r['stamp'],n=r['n'],id=i,indices=r['indices'],approach_drift=r['approach_drift'],
            approach_p95=r['approach_p95'],changes=r['both']['rail']['jaw_changes'],goals=r['both']['rail']['jaw_sequence'])
        for j,(role,series)in enumerate([('rail',a),('candidate',b)]):
            t=r['both'][role]
            assert t['jaw_changes']==item['changes']and t['jaw_sequence']==item['goals']
            v,parts=movement(rec,series,r,role)
            assert v==reports['outputs'][i]['status'][role]
            assert np.max(abs(np.array(data['loops'][i][j])-parts['carried']))<=.000005001
            summary[role].append(parts)
            stats0={}
            for key in ['gripped','slip','closing','opening50','middle','approach']:
                if key not in r['windows']:continue
                l,h=r['windows'][key]
                stats0[key]={m:describe(p[l:h])for m,p in parts.items()}
            if v['fault']:
                assert i==5
                idx=v['fault']['index']
                seq,fault=carried(rec,series)
                peak=np.abs(seq[-1,:6]-rec.sent[idx]['measured_at_send'][:6])
                v['axis']=int(np.argmax(peak)+1)
                v['peak_deg']=rnd(np.degrees(peak.max()))
                v['existing_deg']=rnd(np.degrees(JOINT_TRACKING_LIMIT))
            item[role]=dict(coverage=v,near=t['near'],slices=stats0,motion=t['motion'],
                      angle=t['sections']['gripped']['angle_mean'])
        result.append(item)
    assert orth<1.e-9
    for role in summary:assert aggregate(summary[role],rows)==reports['groups'][role]
    return dict(trials=result,orthogonal_max_error=orth)
def compact(x):
    return {k:{s:short(r)for s,r in v.items()} for k,v in x.items()}
def evidence(name):
    prep(False)
    extend()
    lock=val('locked')
    assert name==lock['choice'] and sha(OUT/'development.json')==lock['development']
    info=val('development')
    assert sorted(info['rows'])==sorted(['rail',*info['index']])
    assert len(info['index'])==36 and info['order'][0]==name
    it=info['index'][name]
    assert it['weight']==lock['head']
    published={}
    ledger=val('ledger')
    plans={}
    for family in FAMILIES:
        v=val(family+'_plan')
        plans[family]=dict(winner=val(family+'_winner')['selected'],initial=v['initial'],steps=v['steps'],
             interval=v['interval'],batch=v['train']['batch'],sequences=v['train']['sequences'],schedule=v['train']['samples'],
             temporal=v['train']['sequential'],source=sha(OUT/(family+'_plan.json')),arms=sorted(v['plans']),
             passed=all(len(v['smoke'][k])==2 for k in v['plans']))
        assert all(sha(OUT/k)==h for k,h in v['source'].items())
    for k,entry in info['index'].items():
        assert sha(OUT/(k+'_best.pt'))==entry['weight'] and sha(OUT/(k+'_history.json'))==entry['trace']
        assert val(k+'_done')['station_ok'] and val(k+'_replay')['station_ok']
    pub=dict(lock=lock,bundle=val(name+'_bundle'),verification=val(name+'_verification'),code=id_source(),
          scripts_checked=len(id_source()),station_ok=clean(),hardware_calls=0,installed=False,at=clock())
    assert pub['bundle']['weight']==sha(OUT/(name+'_offline.pt'))==pub['verification']['weight']
    assert pub['bundle']['head']==lock['head'] and pub['bundle']['adapter']==sha(OUT/'offline_adapter.py')
    assert pub['verification']['jaw']==pub['bundle']['jaw']==JAW_HASH
    assert pub['verification']['at']>=lock['at'] and val(name+'_held')['at']>=lock['at']
    published['provenance']=pub
    published['data']=dict(ledger=ledger,original={s:val(s+'_stats')for s in ('train','val','test')},
        extra=val('wide')['splits'],transition=val('post')['data'],plans=plans,
        latest_only={s:val('train_z_'+s)['by_age'][0]for s in ['original','recent','past']})
    published['training']=info['index']
    scores={n:dict(order=info['order'].index(n)+1,original_cost=r['cost'],combined=r['total'],
         terms=r['parts'],peak=r['tail']['peak'],p90=r['tail']['p90'])for n,r in info['rows'].items()}
    published['ranking']=scores
    # Split compact development metrics into bounded, task-specific files.
    for j in range(4):
        keys=sorted(info['rows'])[j*10:(j+1)*10]
        published['comparisons_'+str(j+1)]={n:info['rows'][n]['outcome']for n in keys}
    published['trials']=per_record(name)
    published['one_step']={k:compact(v)for k,v in val(name+'_replay')['groups'].items()}
    multi=val(name+'_multi')
    published['response']=dict(train=multi['train'],val=multi['val'],checks=multi['checks'],kernel=multi['kernel'],
        simulation={k:{a:{key:row[key]for key in ('rail','candidate','errors','usable','total')}for a,row in g.items()}
            for k,g in multi['simulation'].items()})
    published['updates']={k:dict(fresh=val(k+'_updated'),rest=val(k+'_cold'))for k in ['rail',name]}
    published['trajectory']=dict(sensitivity=val(name+'_sensitivity')['results'],long=val(name+'_long')['results'],
            diagnostic=val(name+'_isolate'))
    published['perception']=dict(held=val(name+'_held'),precision=val(name+'_precision'),swap=val(name+'_swap')['rows'])
    published['transition']={k:{a:r[a]for a in ['raw','matched','carried','forecast','early','late']if a in r}
             for k,r in val(name+'_lag')['results'].items()}
    for k in published['transition']:
        r=published['transition'][k]
        for edge in ['early','late']:
            r[edge]={name:v for name,v in r[edge].items() if name in ['raw','matched']}
    assert clean()
    return published
def main():
    table=evidence(val('locked')['choice'])
    folder=OUT/'public_summary'
    folder.mkdir(exist_ok=True)
    for k,v in table.items():
        path=folder/(k+'.json')
        text=json.dumps(v,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n'
        if not path.exists():
            with path.open('x',encoding='utf8')as f:f.write(text)
        # Recompute with the original export timestamp on a second audit.
        old=read(path)
        if k=='provenance':v['at']=old['at']
        assert v==old
        print(k,len(text),flush=True)
    print('PASS EVIDENCE',flush=True)
if __name__=='__main__':main()
